# EVOX-AI Known Limitations

## Model quality and evidence

- **Image calibration/OOD:** no checkpoint-bound calibration artifact is
  installed. The saved Phase 27 experiment trained a fresh random encoder/head
  and used uniform noise as OOD input; its metrics do not validate the Phase 26
  model. Confidence calibration and real OOD detection remain unverified.
- **Audio:** the 35-class Speech Commands model scored 8.0% top-1 / 3.9% macro F1
  on its 175-sample test subset. This is weak performance; labels are
  experimental. Inference is CPU-capable.
- **Video:** the five-class UCF101 model scored 28.6% top-1 / 8.9% macro F1 on
  only seven clips. Its observed predictions were all `BabyCrawling`; top-5
  accuracy is 100% because top-5 includes all five classes and is not useful.
- **Text:** Phase 25.1 scored 68.2% accuracy / 68.3% macro F1 on a 500-example
  AG News test subset. This is substantially stronger than audio/video but is
  not a full-dataset result.
- **Multimodal fusion:** `configs/evox.yaml` has no generic EVOX checkpoint.
  Generic `EVOX.predict()` and the fusion workspace therefore use a random
  shared head. Phase 36 labels these outputs untrained and does not present
  predicted class/confidence as meaningful.
- **Image-text reasoning/retrieval:** Phase 32 used hashed bag-of-words text
  vectors and frozen randomly initialized image features. Cross-attention
  category accuracy was 84.8%; retrieval Recall@10 was 12.0% image-to-text and
  10.8% text-to-image on 250 held-out pairs. These are exploratory and do not
  demonstrate semantic retrieval quality.
- **Explainability:** Phase 33’s image/audio/video/multimodal models were
  randomly initialized; text used a hand-coded keyword rule. The saved outputs
  verify method execution only, not explanations of deployed models.
- **Phase 34:** advanced replay/EWC components and unit tests exist, but its
  CIFAR-10 continual-learning benchmark is **INCOMPLETE** and has no metrics.
  Phase 36 did not retry the Phase 34 data download.
- **Cross-modal datasets:** no verified genuine audio-text or video-text pairs
  are available, so those retrieval tasks are untested.

## Application and deployment

- Optional checkpoints are local ignored artifacts. A clean Git checkout does
  not contain text/audio/video model weights, the CIFAR-10 checkpoint, or the
  calibration JSON. The runtime reports missing optional artifacts.
- The API’s text, audio, and video endpoints require their configured artifacts;
  generic text returns 404 when the trained checkpoint/vocabulary are absent.
- Docker CLI/Compose is unavailable in the implementation host. Docker image
  builds and containerized deployment were not verified.
- Cloud Run manifests have placeholders and require artifact provisioning,
  Secret Manager configuration, service URL wiring, a billing-enabled project,
  an explicit service invocation IAM policy, and deployment verification.
  Invocation IAM is managed outside these service manifests: decide whether the
  UI is public or authenticated and restrict API invokers to intended callers.
  No cloud deployment or URL is claimed.
- Cloud Run local filesystems are disposable. Durable user uploads/state are not
  implemented; current image history is held in Streamlit session state only.
- Free-tier quotas are usage-based, can vary by billing/region, and do not
  guarantee a zero bill. Network, registry, storage and egress charges may
  apply.
- CORS origins must be set explicitly when browser clients call the API. The
  supplied Streamlit UI makes server-side API requests.

## Dataset and licensing

- CIFAR-10, AG News, and UCF101 reuse/redistribution terms remain unverified in
  the project records. Speech Commands declares CC BY 4.0 and requires
  attribution. Do not commit or redistribute raw data without confirming
  terms.
- Phase 26 used the official CIFAR-10 training partition split 45,000/5,000 and
  the official 10,000-image test set. Phase 25.1 used 2,000 AG News train and
  500 test examples. Phase 28 used 700/175/175 speaker-disjoint Speech Commands
  samples. Phase 29 used 12/7 UCF101 clips in five classes. Phase 32 used 1,000
  train / 250 validation / 250 test Fashion Product Images pairs.
