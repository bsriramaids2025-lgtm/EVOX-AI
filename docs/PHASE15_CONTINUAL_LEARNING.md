# Phase 15 Continual Learning

Adds opt-in, model-agnostic primitives: bounded seeded reservoir replay,
diagonal empirical Fisher EWC, temperature-scaled LwF KL loss, a callback-based
task sequencer, and task accuracy/forgetting/transfer summaries. Existing
TrainingEngine behavior is unchanged.

ReplayBuffer accepts only MultimodalSample objects explicitly marked as
training data; it stores references and labels, not decoded tensors. EWC and
LwF operate on the caller's model/logits and require caller-supplied batches
and loss/teacher preparation. Save their state dictionaries alongside model
checkpoints. The YAML is an example configuration and is not auto-loaded by
TrainingEngine.

Tests use synthetic CPU inputs. No real continual-learning experiment or
strategy comparison was run; metrics are not reported. Fair comparisons need
identical ordered tasks, data splits, seeds, compute, and evaluation intervals.
