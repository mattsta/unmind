# Security and privacy

## Reporting

Please report vulnerabilities privately through the repository's **Security → Report
a vulnerability** page, not in a public issue.

## What to know before using unmind with real people

- **State is personal data.** `storage.root` holds complete conversations in plain
  form. Adapters, snapshots, merged models and graduated bases can reproduce what a
  user said. Protect and delete them like the conversations themselves.
- **Users are separated against mistakes, not attackers.** All users of a state root
  share one process and one filesystem. unmind does not authenticate anyone.
- **Users can teach the model falsehoods**, which then persist in _their_ adapter.
  Do not share adapters between people, or merge one into a shared model, without
  reviewing it.
- **`unlearn` is not deletion.** Use `unmind reset`, then remove backups, exports,
  uploads and logs.
- **The event log contains message text** unless
  `telemetry.include_response_text: false`.

## Safeguards in the code

- User, tier and snapshot names cannot escape the state root.
- Optimizer and adapter files are loaded with `weights_only=True`.
- Hub uploads are private unless explicitly made public.

Base models come from wherever `model.name` points. Use sources you trust.
