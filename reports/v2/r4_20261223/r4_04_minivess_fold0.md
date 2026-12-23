# R4-04 MiniVess Fold 0 瓶颈局部窗口注意力挑战

- fold=0; test volumes=14; spec=staggered_yz ky=2,kz=2; frozen fold-0 seg evaluator

| Arm | PSNR full | PSNR miss | clDice | Skel F1 | Skel Rec | Skel Prec | params | clean infer s (mv08) | peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AD_old | 32.395 | 31.148 | 0.8641 | 0.6698 | 0.6633 | 0.6855 | 894562 | 2.67 | 5420.9 |
| AD_winattn | 32.344 | 31.096 | 0.8642 | 0.6700 | 0.6606 | 0.6889 | 855681 | 2.67 | 5420.8 |
| UNet3D_C | 32.269 | 31.020 | 0.8681 | 0.6820 | 0.6611 | 0.7158 | 1027969 | 2.03 | 3765.2 |

| Paired delta (14 vols) | d(clDice) | d(Skel F1) | d(PSNR full) | d(PSNR miss) |
|---|---:|---:|---:|---:|
| winattn_minus_AD_old | +0.0001 | +0.0002 | -0.052 | -0.051 |
| winattn_minus_UNet | -0.0039 | -0.0120 | +0.074 | +0.076 |

- Gate 1 (vs AD_old: clDice>=+0.005, SkelF1>=+0.005, PSNRfull>=-0.10): FAIL — observed d_clDice=+0.0001, d_SkelF1=+0.0002, d_PSNRfull=-0.052 dB
- Gate 2 (vs UNet: clDice>=+0.003, SkelF1>=0, PSNRfull>=+0.05): FAIL — observed d_clDice=-0.0039, d_SkelF1=-0.0120, d_PSNRfull=+0.074 dB; 止损：不补第二种子，保留简单 AD 结构（负结果归档）
- Protocol parity: identical staggered_yz/fold0/seed0/3000 updates/batch1×accum8/lr3e-4/fp16 AMP/w_topo=0/w_grad=0.25; only bot2_type differs; params 855,681 vs 894,562 (-4.35%), below UNet3D (1,027,969) and within ±10%. Clean single-volume (mv08) inference time equal 2.67 s for both AD variants vs 2.03 s UNet3D; peak GPU allocated 5420.9 MB (AD) vs 3765.2 MB (UNet3D).
