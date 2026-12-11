# Runtime artifacts

Place trusted, authorized copies at the paths below. The V16.2 ONNX files form a pair,
and their metadata is provided at checkpoint model.json. For Z-M, put a line with the
SHA-256 below, two spaces and the filename z-m.pt in models/private/SHA256SUMS.
The plant loader verifies the encoder against model.json and the PPO catalog verifies
its checkpoint. Check each downloaded or supplied file against this table.

| Checkout-relative path | SHA-256 |
| --- | --- |
| models/private/z-m.pt | 6509b034634f6a49f373ff3e250adc3ad3ab08359ea07042b8cc3479e0ea4057 |
| checkpoints/v16.2-space-e8072fda/model.onnx | afe9ce38f8083d25082d56cec735d5229d5a762faf798833ba879e5c791a3b2c |
| checkpoints/v16.2-space-e8072fda/encoder.onnx | 572e981dfefbd25cbe888c44bffb6274dc14dab83fc8ac6acb5ec76d7d2aca02 |
| checkpoints/advanced-v2/ppo/best.pt | ca779b067fd989f7516a67eaf513b7ff406b31fc713e02bd6f245fc5ed732ff2 |
