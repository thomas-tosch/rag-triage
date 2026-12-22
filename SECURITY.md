# Security and privacy

Keep real traces, checkpoints, review files, generated reports, model weights and credentials out of Git. **A filtered report still contains every record.** Use synthetic examples in public issues.

The evaluator reads each file once and holds the parsed records in memory. Check file sizes before processing untrusted inputs. Inside the checkout, write private reports to a subdirectory of `runs/`. If you use an external directory, check who can read it.

Use pinned runtime binaries and trusted local model and index directories. The Windows generation runner starts a temporary server for one local user. Keep it on loopback.

Report vulnerabilities privately through the repository if available. Otherwise ask the maintainer for a private channel before sending details. There is no guaranteed response time.
