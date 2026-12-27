"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import ast
from pathlib import Path


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def flashrl():
    import torch
    sys.path.insert(0, str(Path('src/bitwise_flashrl').resolve()))
    from grpo import grpo_tis_loss_torch
    tree = ast.parse(Path('scripts/train_grpo_lora.py').read_text())
    parser, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_args']
    options = [arg.value for n in ast.walk(parser) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument'
               for arg in n.args if isinstance(arg, ast.Constant)]
    mapping, = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and ast.unparse(n.targets[0]) == 'tis_clip']
    if '--tis-clip' not in options or ast.unparse(mapping.value) != 'args.tis_clip if args.tis_clip > 0 else None':
        raise RuntimeError('review CLI mapping')
    call, = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'grpo_tis_loss_torch']
    forwards = any(k.arg == 'tis_clip' and ast.unparse(k.value) == 'tis_clip' for k in call.keywords)
    data = {'forwards_tis_clip': forwards, 'explicit_no_is': '--no-is' in options or '--no_is' in options}
    for name, clip, ratios in [('equal', None, [1, 1, 1]), ('raw', None, [.25, 4, 8]),
                               ('cap', 3. if mutant else 2., [.25, 4, 8])]:
        x = torch.tensor([-2., -2., -2.], dtype=torch.float64, requires_grad=True)
        rollout = x.detach() - torch.tensor(ratios, dtype=x.dtype).log()
        loss, metrics = grpo_tis_loss_torch(x, rollout, torch.tensor([2., -1., 7.]),
                                           torch.tensor([1., 1., 0.]), tis_clip=clip)
        loss.backward()
        data[name] = [round(v, 9) for v in (-x.grad[0].item(), 2*x.grad[1].item(),
                      x.grad[2].item(), loss.item(), metrics['tis_clip_frac'])]
    # Exercise the actual disabled gradient, including the masked token.
    if data["explicit_no_is"]:
        data["explicit_no_is"] = any(
            k.arg == "no_is" and ast.unparse(k.value) == "args.no_is" for k in call.keywords
        )
        x = torch.tensor([-2., -2., -2.], requires_grad=True)
        loss, _ = grpo_tis_loss_torch(x, torch.tensor([-4., -1., -9.]),
                                     torch.ones(3), torch.tensor([1., 1., 0.]),
                                     tis_clip=None, no_is=True)
        loss.backward()
        data["unit_weights"] = x.grad.tolist() == [-.5, -.5, 0.]
    else:
        data["unit_weights"] = False
    from bitwise_qwen3 import MergedLoRALinear
    layer = MergedLoRALinear(torch.ones(2, 2, dtype=torch.bfloat16), 1, 1.)
    with torch.no_grad():
        layer.lora_A.fill_(1.).add_(2e-5)
        data["fp32_master"] = (layer.lora_A.min().item() > 1
                               and layer.lora_A.dtype == layer.lora_B.dtype == torch.float32
                               and layer.effective_weight().dtype == torch.bfloat16)
    return data


result = flashrl()
print(json.dumps(result, allow_nan=False))
