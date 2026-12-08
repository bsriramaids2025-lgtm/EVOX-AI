"""Offline Phase 38 Split-CIFAR10 continual-learning benchmark."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import platform
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evox.learning.continual import EWC, RetentionMetrics, lwf_distillation_loss
from evox.learning.continual_advanced import ClassBalancedReplayBuffer, OnlineEWC

TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
METHODS = ["naive", "ewc", "online_ewc", "lwf", "class_balanced_replay", "hybrid"]


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                                 nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(32, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_local_cifar(root: Path, train_per_class: int, test_per_class: int, seed: int) -> tuple[list, dict]:
    """Read the existing Python pickle files; this function has no download path."""
    names = [*(f"data_batch_{i}" for i in range(1, 6)), "test_batch"]
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Local CIFAR-10 files missing: {missing}; no download attempted.")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
    train_x, train_y = [], []
    for name in names[:5]:
        with (root / name).open("rb") as stream:
            batch = pickle.load(stream, encoding="bytes")
        x, y = np.asarray(batch[b"data"]), np.asarray(batch[b"labels"])
        if x.shape != (10_000, 3072) or x.dtype != np.uint8 or y.shape != (10_000,) or y.min() < 0 or y.max() > 9:
            raise ValueError(f"Invalid local CIFAR-10 batch: {name}")
        train_x.append(x.reshape(-1, 3, 32, 32)); train_y.append(y)
    with (root / "test_batch").open("rb") as stream:
        batch = pickle.load(stream, encoding="bytes")
    test_x, test_y = np.asarray(batch[b"data"]), np.asarray(batch[b"labels"])
    if test_x.shape != (10_000, 3072) or test_x.dtype != np.uint8 or test_y.shape != (10_000,):
        raise ValueError("Invalid local CIFAR-10 test batch")
    train_x, train_y = np.concatenate(train_x), np.concatenate(train_y)
    train_x = torch.from_numpy(train_x.copy()).float().div_(255)
    test_x = torch.from_numpy(test_x.reshape(-1, 3, 32, 32).copy()).float().div_(255)
    train_y, test_y = torch.from_numpy(train_y.copy()), torch.from_numpy(test_y.copy())
    generator = torch.Generator().manual_seed(seed)
    tasks = []
    for a, b in TASKS:
        tr = torch.where((train_y == a) | (train_y == b))[0]
        te = torch.where((test_y == a) | (test_y == b))[0]
        tr = tr[torch.randperm(len(tr), generator=generator)[:train_per_class * 2]]
        te = te[torch.randperm(len(te), generator=generator)[:test_per_class * 2]]
        if len(tr) != train_per_class * 2 or len(te) != test_per_class * 2:
            raise ValueError("Insufficient real CIFAR-10 examples for requested mode")
        tasks.append((train_x[tr], train_y[tr], test_x[te], test_y[te]))
    return tasks, {"root": str(root), "files": hashes, "train_examples": 50_000, "test_examples": 10_000}


def run_method(method: str, tasks: list, *, epochs: int, batch_size: int, seed: int, deadline: float) -> dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    ewc = EWC(model, strength=20) if method == "ewc" else OnlineEWC(model, strength=20, gamma=.9) if method in ("online_ewc", "hybrid") else None
    replay = ClassBalancedReplayBuffer(200, seed) if method in ("class_balanced_replay", "hybrid") else None
    teacher = None; matrix=[]; losses=[]; inference_ms=[]; training_seconds=0.0
    start=time.perf_counter()
    for task_i,(x,y,tx,ty) in enumerate(tasks):
        train_start=time.perf_counter()
        model.train()
        for _ in range(epochs):
            order=torch.randperm(len(x))
            for offset in range(0,len(x),batch_size):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Benchmark timeout during {method}, task {task_i + 1}; partial method excluded.")
                ix=order[offset:offset+batch_size]; bx,by=x[ix],y[ix]
                if replay and len(replay):
                    samples=replay.sample(min(16,len(replay)))
                    bx=torch.cat((bx,torch.stack([s[0] for s in samples]))); by=torch.cat((by,torch.tensor([s[1] for s in samples])))
                logits=model(bx); loss=F.cross_entropy(logits,by)
                if ewc and task_i: loss=loss+ewc.penalty(model)
                if method=="lwf" and teacher is not None:
                    with torch.no_grad(): teacher_logits=teacher(bx)
                    loss=loss+lwf_distillation_loss(logits,teacher_logits,2.0)
                optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        if replay is not None:
            for xx,yy in zip(x,y): replay.add(xx,int(yy),split="train")
        if ewc:
            batches=[(x[i:i+batch_size],y[i:i+batch_size]) for i in range(0,len(x),batch_size)]
            ewc.estimate(model,batches,lambda m,z:F.cross_entropy(m(z[0]),z[1]),max_batches=5)
        training_seconds += time.perf_counter()-train_start
        if method=="lwf": teacher=SmallCNN(); teacher.load_state_dict(model.state_dict()); teacher.eval()
        model.eval(); row=[]
        with torch.inference_mode():
            for old in range(task_i+1):
                _,_,vx,vy=tasks[old]; t=time.perf_counter(); pred=model(vx).argmax(1); inference_ms.append((time.perf_counter()-t)*1000)
                row.append(float((pred==vy).float().mean()))
        matrix.append(row)
    elapsed=time.perf_counter()-start
    summary=RetentionMetrics(matrix).summary()
    return {"method":method,"accuracy_matrix":matrix,"task_learning_accuracy":[r[-1] for r in matrix],
            "average_accuracy":summary["average_accuracy"],"average_forgetting":summary["average_forgetting"],
            "backward_transfer":summary["backward_transfer"],"mean_training_loss":float(np.mean(losses)),
            "training_seconds":training_seconds,"method_seconds":elapsed,"inference_ms_per_task_eval":inference_ms,
            "mean_inference_ms_per_task_eval":float(np.mean(inference_ms)),"replay_items":len(replay) if replay is not None else 0,
            "replay_memory_bytes_float32":len(replay)*3*32*32*4 if replay is not None else 0}


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("smoke","quick","full"),default="smoke")
    parser.add_argument("--data-root",type=Path,default=Path("data/raw/images/cifar10"))
    parser.add_argument("--output-dir",type=Path,default=Path("experiments/phase38"))
    parser.add_argument("--timeout-seconds",type=float,default=600)
    args=parser.parse_args()
    if args.mode=="smoke": train_pc,test_pc,epochs,batch=20,20,1,32
    elif args.mode=="quick": train_pc,test_pc,epochs,batch=500,500,2,32
    else: train_pc,test_pc,epochs,batch=5000,1000,5,128
    args.output_dir.mkdir(parents=True,exist_ok=True)
    tasks,provenance=load_local_cifar(args.data_root,train_pc,test_pc,42)
    config={"mode":args.mode,"seed":42,"task_order":TASKS,"train_examples_per_class":train_pc,"test_examples_per_class":test_pc,"epochs":epochs,"batch_size":batch,"methods":METHODS,"timeout_seconds":args.timeout_seconds}
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    config["runtime"]={"python":platform.python_version(),"pytorch":str(torch.__version__),"device":"cpu"}
    (args.output_dir/"config.json").write_text(json.dumps(config,indent=2))
    (args.output_dir/"dataset_provenance.json").write_text(json.dumps(provenance,indent=2))
    results={}; deadline=time.monotonic()+args.timeout_seconds; status="complete"
    for method in METHODS:
        if time.monotonic()>=deadline: raise TimeoutError(f"Benchmark budget exceeded before {method}; partial results retained.")
        try:
            results[method]=run_method(method,tasks,epochs=epochs,batch_size=batch,seed=42,deadline=deadline)
        except TimeoutError as exc:
            status="incomplete_timeout"
            (args.output_dir/"timeout.txt").write_text(str(exc),encoding="utf-8")
            break
        results[method]["completed_methods"] = list(results)
        (args.output_dir/"per_method_metrics.json").write_text(json.dumps(results,indent=2))
    with (args.output_dir/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["method","average_accuracy","average_forgetting","backward_transfer","mean_training_loss","training_seconds","method_seconds","mean_inference_ms_per_task_eval","replay_items","replay_memory_bytes_float32"]
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); writer.writeheader(); writer.writerows(results.values())
    plt.figure(figsize=(9,5))
    for name,result in results.items(): plt.plot(range(1,len(result["task_learning_accuracy"])+1),result["task_learning_accuracy"],marker="o",label=name)
    plt.xlabel("Task stage"); plt.ylabel("Accuracy on current task"); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(args.output_dir/"learning_curves.png",dpi=140); plt.close()
    summary={"status":status,"mode":args.mode,"dataset":provenance,"config":config,"methods":results}
    (args.output_dir/"experiment_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:{"average_accuracy":v["average_accuracy"],"average_forgetting":v["average_forgetting"],"training_seconds":v["training_seconds"]} for k,v in results.items()},indent=2))

if __name__=="__main__": main()
