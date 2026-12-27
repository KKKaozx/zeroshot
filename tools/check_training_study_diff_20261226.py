import torch, sys; from pathlib import Path
O = Path(__file__).resolve().parents[1]/'reports/training_study_20261226'; a, b = [torch.load(O/x, map_location='cpu', weights_only=False)['state'] for x in sys.argv[1:3]]
d = [(k, float((a[k].float()-b[k].float()).abs().max())) for k in a]; print(sys.argv[1:3], 'different tensors %d of %d, largest difference %.2e' % (sum(v > 0 for _, v in d), len(d), max(v for _, v in d)))
