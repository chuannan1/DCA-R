# Upstream sources

The backbone follows [Task-Adapter](https://github.com/bedman367/Task-Adapter),
commit `04d755d091df61fd3a6b7a94bbc41edc5cf9548c`.
`taskadapter.lock.json` records the SHA-256 of the three external Python files
loaded at runtime. `tools/fetch_taskadapter.py` downloads them into `.vendor/`,
which is excluded from version control. The loader checks these hashes before
importing the backbone. The upstream files are not edited in place.

The frame sampler and transforms in `dcar/episodic.py` are adapted from
Task-Adapter's `dataset.py`. The changes add relative-path annotations,
configurable frame names, per-episode source metadata, and a picklable identity
function for worker processes. The original temporal sampling, per-frame
crop policy, class sampling and support/query ordering are retained.

Task-Adapter did not provide a `LICENSE` file at the inspected commit, and its
GitHub license field was empty when checked on 2026-12-05. This release candidate
does not assign a license to upstream or derived code. Distribution permissions
and the project's own license need to be settled before public release.
Downloading an external dependency does not establish redistribution rights.

OpenAI [CLIP](https://github.com/openai/CLIP) supplies the pretrained weights,
tokenizer and frozen text encoder. Its source is pinned in `requirements.txt`.
Refer to the upstream repository for its license and model download information.

Please cite Task-Adapter when using its backbone:

```bibtex
@inproceedings{cao2024task,
  title={Task-Adapter: Task-specific Adaptation of Image Models for Few-shot Action Recognition},
  author={Cao, Congqi and Zhang, Yueran and Yu, Yating and Lv, Qinyi and Min, Lingtong and Zhang, Yanning},
  booktitle={Proceedings of the 32nd ACM International Conference on Multimedia},
  pages={9038--9047},
  year={2024}
}
```
