#!/usr/bin/env bash
# =============================================================================
# SPUR-MPM v2 · R5 完整复现命令集（神经元功能保真与预训练配对验证，2026-12-25）
# =============================================================================
# 基线：branch `spur-mpm-v2`；Q0 修复基线 `1e8567c`；R4 终审 `a4fcc89`。
# 设计文档：docs/v2_plan/R5_20261225/README.md、EXECUTION.md
# 双审阅综合：reports/v2/r5_20261225/review.md
# 主表与汇总：reports/v2/r5_20261225/summary.md（由 build_r5_master_tables.py 自动生成）
# 真实启动脚本归档：runs_v2/r5_20261225/logs/launch_*.sh
#
# 【算力与纪律】
#   - 当前机器 MUSE_new 物理 GPU 0/1/2 可用（旧故障 GPU 2 已移除，现 GPU 2 = 原 GPU 3）；
#     共享卡，严禁干扰其他进程；大模型权重、训练 run 与预测缓存落 /ssd2。
#   - CPU-only 脚本一律显式 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 并 taskset 绑核；
#     不使用变量展开启动环境变量赋值（避免 shell 词法拆分与不可复现）。
#   - 主评估窗 5 部测试片各 [0,1600)（00.08 开发段 [0,1600) 与校准段 [1700,3336) 严格分离）。
#   - 主终点：冻结 raw-ADU 参考事件目录 equal_precision_recall.test_at_z3（n_ref=27,400），
#     tp+fn==n_ref、fp_per_min_per_cell=fp/(duration_min*n_rois)。
#   - 本文件为按真实执行记录整理的复现脚本，不保证单次自上而下无干预连续跑完。
#
# 【完成状态（2026-12-28 双独立终审后）】
#   DONE : Q0 16 项修复与回归（239 passed, 0 failed, 0 xfailed）、P0 相位选择、
#          P0/P1/P2/M1/U1/S2/Timing、T0/T1/T2 训练与 11 份 eval_*.json（全零 pending）、
#          主表汇总与 5 张论文主图。F4/F2/F8 在 manifest 中均记
#          `done (1600f planned window)`；eval JSON 原始 is_preliminary=True 仍保留如实披露。
# =============================================================================

set -euo pipefail
cd /ssd1/wjb/SPUR-MPM

# -----------------------------------------------------------------------------
# 0. 公共路径（RUNS_R5 为相对路径符号链接，指向 /ssd2 真实 run 目录）
# -----------------------------------------------------------------------------
export REPORTS_R5=reports/v2/r5_20261225
export CACHE_V2=/ssd2/wjb/SPUR_MPM_v2_ssd2
export PRED_CACHE="$CACHE_V2/r5_pred_cache_20261225/ky4"
export RUNS_R5=runs_v2/r5_20261225
export ARCHIVE_DIR="$CACHE_V2/r5_archives_20261225"
export WRAP="$RUNS_R5/logs/run_with_thp_off.py"
# runs_v2/r5_20261225 -> /ssd2/wjb/SPUR_MPM_v2_ssd2/r5_runs_20261225
# 原始大 JSON 与切片缓存归档：/ssd2/wjb/SPUR_MPM_v2_ssd2/r5_archives_20261225/
#   11 份 eval_*.json（~315 MiB）与 extracted_slices.npz（11 MiB）已移出 git 并归档至
#   "$ARCHIVE_DIR"（含压缩备份 r5_raw_eval_and_slices_20261225.tar.gz 与 ARCHIVE_SHA256SUMS.txt）；
#   build_r5_master_tables.py / plot_r5_figures.py 均默认通过 --archive-dir "$ARCHIVE_DIR" 复算。

# -----------------------------------------------------------------------------
# 1. Q0 回归与 Gate 0 门控（16 项修复：原 7 项 + 双审阅新增 9 项）  [DONE]
#    证据：reports/v2/r5_20261225/fixes.md、review.md
#    关键修复：Y 翻转双掩码清零（单次掩码 + 同步翻转 + 归一化后重清零）、
#    SamplingSpecV2 多 ky 独立分层与物理 µm 距离图、严格 LOO 基线锚定、
#    冻结 raw-ADU 参考事件目录与最优匹配器、Dev/Calib 分离、导出融合前 mu_raw/var_prior、
#    统一胞体推理入口、直接加法测时、bf16 推理防 FP16 溢出。
#    溢出方向更正：evaluate.py 原默认 FP16 autocast 导致 BF16 训练的后期权重
#    （r5_t1_control_last）在推理时溢出；改为优先 BF16 autocast 后恢复有限出分。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m pytest spur_mpm/v2/tests -q
# → 239 passed, 0 failed, 0 xfailed
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_phase0_check

# -----------------------------------------------------------------------------
# 2. P0 训练侧信息量代理选相位（ky=4，5 部训练片 1,788 ROI，100% CPU）  [DONE]
#    证据：phase_choice.csv（240 行）、phase_choice.md
#    训练侧 static_p0 漏扫（W=2，5 片累加）：(ROI,y) 行对 12,980/17,341、
#    逐 ROI 像素 93,655/124,913、片内去重物理像素 93,540/124,766；
#    zero_hit = 至少存在一个未命中窗口的 ROI 数；
#    static W=2 q05=0.001154 (1×) / 0.000193 (6×) vs 任意 PSIS 循环排列 0.2500；
#    旋转模式 J=1/4 为多起点平均构造恒等式（用于去重，非物理最优证明）。
#    锁定 P=PSIS [0,2,1,3] 并去重，不新增第三种采样方法。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_r5_p0_phase_choice

# -----------------------------------------------------------------------------
# 3. 预训练骨干冒烟门控（GPU 1，105/105 键 strict 加载 + 1-step + 20-step）  [DONE]
#    证据：pretrained_smoke.md
#    冻结 DINOv3 ViT-S/16（21.59M，SHA256 2a1ec16a...）+ 0.3 Hz SRDTrans
#    （1.80M，SHA256 6d0aea4e...，CC-BY-4.0 权重 / GPL-3.0 代码，与 Neurofinder 零重叠）；
#    T1/T2 可训参数 1,851,123 vs 1,853,733（差 +0.141%），峰值 reserved 3.77 / 9.25 GiB，
#    4000 updates 外推 11.34 / 14.75 h → PASS，无需降级。
#    命令记录（GPU 1，非 CPU-only；此处仅存档，不在 CPU 批处理中执行）：
#      env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
#        python3 -m pytest spur_mpm/v2/tests/test_r5_pretrained_models.py -q
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# 4. T0 / T1 / T2 训练（均 4000 有效更新，grad_accum=8，bf16，seed=0）  [DONE]
#    采样清单对照（务必区分，T0 与 T1/T2 不同）：
#      T0（r5_t0_corrected_ad_recon_pg_dc__s0）：固定 ky=4 PSIS + dist_map_mode=normalized；
#          仅修复输入 Y 翻转双掩码清零、不换损失/骨干；与 r4_05_mixed 同配置对照；
#          best.pt u=800，last.pt u=4000。
#      T1（r5_t1_control__s0）/ T2（r5_t2_full__s0）：严格配对，
#          ky_choices=[4,4,4,2,8]（3:1:1）、ky=4 内 75% PSIS / 25% Static、
#          dist_map_mode=physical_um、low_photon_reductions=[1,4,6,10]；
#          T1：dc_mode=none、func_loss_weight=0.0（强预训练对照）；
#          T2：StrictLOO 基线 + AnatomyDinoGatedMix + pg_soft + 功能损失；
#          best.pt u=600，last.pt u=4000。
#    训练产出在 "$RUNS_R5"/<run_name>/ 下（best.pt / last.pt / resume.pt / summary.json）。
# -----------------------------------------------------------------------------
# env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 \
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-15,32-47 \
#   python3 "$WRAP" -m spur_mpm.v2.train --config spur_mpm/configs/v2/r5_t0_corrected.yaml
# env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 \
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-15,32-47 \
#   python3 "$WRAP" -m spur_mpm.v2.train --config spur_mpm/configs/v2/r5_t1_control.yaml
# env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 \
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-15,32-47 \
#   python3 "$WRAP" -m spur_mpm.v2.train --config spur_mpm/configs/v2/r5_t2_full.yaml

# -----------------------------------------------------------------------------
# 5. 六条件主格评估（ky ∈ {2,4,8} × {1×,6×}）+ P1 + Legacy/Last  [DONE · 11 份]
#    统一：--runs-dir runs_v2/phase2_neurofinder --photon-factors 1,6
#          --max-frames 1600 --dev-frames 1600 --calib-start 1700 --dev-fit-frames 0
#          --noise-estimation blind_obs --eval-native-at-all-factors --matcher optimal
#    仅在真实导出 S2/M1/U1/P2 统一预测缓存的批次写 --dump-pred-dir（"$PRED_CACHE"）；
#    --preview-dir / --resume-dir 使用 "$CACHE_V2/previews/<tag>" 与 "$CACHE_V2/resume/<tag>"。
#    【推理协议差异 · 严禁跨精度/跨分块做因果归因】
#      FP16 组（code_sha 55888e0b，0f3614b 前）：
#        eval_analytic_ky4 (192/32)、eval_analytic_t1_ky2 (192/32)、
#        eval_analytic_t1_ky8 (192/32)、eval_t0_t1_ky4 (128/16)、eval_t2_ky4 (128/16)
#      BF16 组（code_sha d29825de，0f3614b 后）：
#        eval_t2_ky2、eval_t2_ky8、eval_t2_static_ky4、eval_t2_last_ky4、
#        eval_legacy_ky4、eval_last_t0_t1_ky4（全部 128/16）
#      ky=4 主格 T0 / T1 / T2 三臂均在同一 55888e0b (FP16) + 128/16 下严格可比；
#      跨边界 <0.01 的小差值仅作描述性观察。
# -----------------------------------------------------------------------------

# 公共评估函数（显式 env + taskset；tag 对应 preview/resume 目录名）
run_eval_gpu() {
  local gpu="$1"; local tag="$2"; shift 2
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      taskset -c 0-15,32-47 python3 "$WRAP" -m spur_mpm.v2.scripts.eval_neurofinder_phase2 \
    --runs-dir runs_v2/phase2_neurofinder \
    --photon-factors 1,6 --max-frames 1600 --dev-frames 1600 \
    --calib-start 1700 --dev-fit-frames 0 \
    --noise-estimation blind_obs --eval-native-at-all-factors --matcher optimal \
    --preview-dir "$CACHE_V2/previews/$tag" \
    --resume-dir "$CACHE_V2/resume/$tag" \
    "$@"
}

# 5.1 ky=4 主格 + 解析基线（FP16 55888e0b；analytic 192/32，t0_t1 与 t2 128/16，导出统一缓存）
run_eval_gpu 0 analytic_ky4 --ky 4 --tile-xy 192 --overlap-xy 32 \
  --arms I0_static,I0_linear_psis,I0_psis_st,I0_gauss_static,I0_gauss_psis \
  --dump-pred-dir "$PRED_CACHE" --dump-full-video \
  --out-json "$REPORTS_R5/eval_analytic_ky4.json" \
  --out-md "$REPORTS_R5/eval_analytic_ky4.md"

run_eval_gpu 0 t0_t1_ky4 --ky 4 --tile-xy 128 --overlap-xy 16 \
  --arms r5_t0_corrected,r5_t1_control \
  --dump-pred-dir "$PRED_CACHE" --dump-full-video --dump-calib-events \
  --out-json "$REPORTS_R5/eval_t0_t1_ky4.json" \
  --out-md "$REPORTS_R5/eval_t0_t1_ky4.md"

run_eval_gpu 1 t2_ky4_t128 --ky 4 --tile-xy 128 --overlap-xy 16 \
  --arms r5_t2_full \
  --dump-pred-dir "$PRED_CACHE" --dump-full-video --dump-calib-events \
  --out-json "$REPORTS_R5/eval_t2_ky4.json" \
  --out-md "$REPORTS_R5/eval_t2_ky4.md"

# 5.2 ky=2 与 ky=8（解析+T1 为 FP16 192/32；T2 为 BF16 128/16；不导出统一缓存）
run_eval_gpu 2 analytic_t1_ky2 --ky 2 --tile-xy 192 --overlap-xy 32 \
  --arms I0_linear_psis,I0_psis_st,I0_gauss_psis,r5_t1_control \
  --out-json "$REPORTS_R5/eval_analytic_t1_ky2.json" \
  --out-md "$REPORTS_R5/eval_analytic_t1_ky2.md"

run_eval_gpu 1 t2_ky2_t128 --ky 2 --tile-xy 128 --overlap-xy 16 \
  --arms r5_t2_full \
  --out-json "$REPORTS_R5/eval_t2_ky2.json" \
  --out-md "$REPORTS_R5/eval_t2_ky2.md"

run_eval_gpu 2 analytic_t1_ky8 --ky 8 --tile-xy 192 --overlap-xy 32 \
  --arms I0_linear_psis,I0_psis_st,I0_gauss_psis,r5_t1_control \
  --out-json "$REPORTS_R5/eval_analytic_t1_ky8.json" \
  --out-md "$REPORTS_R5/eval_analytic_t1_ky8.md"

run_eval_gpu 0 t2_ky8_t128 --ky 8 --tile-xy 128 --overlap-xy 16 \
  --arms r5_t2_full \
  --out-json "$REPORTS_R5/eval_t2_ky8.json" \
  --out-md "$REPORTS_R5/eval_t2_ky8.md"

# 5.3 P1 静态采样对照 + Legacy / Last 断点（全部 BF16 d29825de + 128/16）
#    注意：真实执行中 eval_legacy_ky4 与 eval_t2_p1_last_ky4 曾合并为同批写独立 JSON，
#    这里按最终文件名列出，所有 11 份 eval_*.json 均已落盘且零 pending。
run_eval_gpu 1 t2_static_ky4_bf16 --ky 4 --tile-xy 128 --overlap-xy 16 \
  --arms r5_t2_full_static \
  --out-json "$REPORTS_R5/eval_t2_static_ky4.json" \
  --out-md "$REPORTS_R5/eval_t2_static_ky4.md"

run_eval_gpu 0 t2_p1_last_ky4_t128 --ky 4 --tile-xy 128 --overlap-xy 16 \
  --arms r5_t2_full_last \
  --out-json "$REPORTS_R5/eval_t2_last_ky4.json" \
  --out-md "$REPORTS_R5/eval_t2_last_ky4.md"

run_eval_gpu 2 legacy_ky4_bf16 --ky 4 --tile-xy 128 --overlap-xy 16 \
  --arms unet3d_l1_psis_ky4,r4_05_mixed_ad_recon_pg_dc \
  --out-json "$REPORTS_R5/eval_legacy_ky4.json" \
  --out-md "$REPORTS_R5/eval_legacy_ky4.md"

run_eval_gpu 0 last_t0_t1_ky4_bf16 --ky 4 --tile-xy 128 --overlap-xy 16 \
  --arms r5_t0_corrected_last,r5_t1_control_last \
  --out-json "$REPORTS_R5/eval_last_t0_t1_ky4.json" \
  --out-md "$REPORTS_R5/eval_last_t0_t1_ky4.md"

# -----------------------------------------------------------------------------
# 6. M1 物理融合离线诊断（同一批融合前 mu_raw/var_prior，none/hard/soft/const_blend/stored） [DONE]
#    证据：fusion_diagnostic.csv（100 行）、fusion_diagnostic.md
#    非否定性结论：6× soft 相对 hard 压制误报爆炸（T2 6.589 → 4.538，ΔF1 +0.0141），
#    T1 const_blend/soft（0.3527）同样具竞争力；stored→offline ΔF1 仅 -0.0011/-0.0013，
#    残差来自片内 tile 融合与拼接反序不可交换 + float16 缓存，不替代独立重训因果。
#    onset_lag_abs_ms 100/100 ≥0（非负）。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 spur_mpm/v2/scripts/run_r5_m1_fusion_diag.py \
  --pred-cache-dir "$PRED_CACHE" --ky 4 --max-frames 1600 \
  --arms r5_t2_full,r5_t1_control --write-final

# -----------------------------------------------------------------------------
# 7. U1 事件可信度与选择性剔除（校准器仅在 00.08 [1700,3336) 拟合一次） [DONE]
#    证据：u1_event_confidence.json、u1_event_confidence.csv（38 行）、u1_event_confidence.md
#    探索性风险排序：6× 池化 Brier 0.3508 劣于常数基线 0.2536；20% 剔除时
#    calibrated TP 保留 0.8629 与 brightness 0.8623 几乎持平（全参考召回 0.3261）；
#    1× FPR 0.4699 劣于 peak_height 0.4281；no_direct_hit_window2 样本量为 0 不可推断。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 spur_mpm/v2/scripts/run_r5_u1_event_confidence.py \
  --pred-cache-dir "$PRED_CACHE" --write-final

# -----------------------------------------------------------------------------
# 8. S2 零训练自动胞体检测（1× 与 6×，7 臂，冻结检测器） [DONE]
#    证据：soma_detection_1x.json/.md、soma_detection_6x.json/.md（各 36 行）
#    参数：score_threshold=0.15, min_area=16, max_area=500, min_distance=8,
#          neighborhood_radius=1, smoothing_sigma=0.3, background_sigma=1.0, corr_weight=0.25；
#    匹配 IoU≥0.2 / 质心≤6 px；Dense 自比对象 F1 上限 0.162。
#    S2 自动 ROI 事件使用每臂独立检测 + 贪心匹配，异于主表冻结 test_at_z3 协议。
#    1× 对象 F1 ≤0.076（I0_linear_psis 0.0756 > T0 0.0728）；
#    6× T1=0.159 接近上限，而 T2=0.021 / I0_gauss_psis=0.029 坍缩（02.01 6× T2
#    score P50=0.1563、>0.15 占 51.36%、填洞 93.34%、最大连通域 87.07%、
#    分水岭 800 区中 704<16 与 12>500 占 95.50% 面积，留 84 个碎点）。
#    Suite2p 隔离安装可行性见 suite2p_feasibility.md（NO-GO for R5 主流程）。
# -----------------------------------------------------------------------------
for FAC in 1 6; do
  env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 16-31,48-63 \
    python3 -m spur_mpm.v2.scripts.run_r4_06a_soma_eval \
    --device cpu --n-frames 1600 \
    --pred-cache-dir "$PRED_CACHE" --photon-factor "$FAC" \
    --arms Dense_self_check,I0_linear_psis,I0_psis_st,I0_gauss_psis,r5_t0_corrected,r5_t1_control,r5_t2_full \
    --out-json "$REPORTS_R5/soma_detection_${FAC}x.json" \
    --out-md "$REPORTS_R5/soma_detection_${FAC}x.md"
done

# -----------------------------------------------------------------------------
# 9. P2 同总扫描行数时间预算回放（ky=4，1×/6×，4 相位独立评分） [DONE]
#    证据：temporal_budget.csv（84 行）、temporal_budget.md
#    修正 4 相位预平均 bug 后单次 25% 预算独立评分：
#      1× dense linear 0.4785 / PCHIP 0.4788；I0_psis_st 0.5365 / T0 0.5179 /
#      T2 0.5113 领先，而 T1 0.4694 / I0_gauss 0.4469 低于 dense（不可写“全面胜出”）。
#      6× dense 跌至 linear 0.2972 / PCHIP 0.2914，全部 5 个稀疏臂显著领先
#      （T0 0.3672, T2 0.3505, T1 0.3471, I0_psis_st 0.3332, I0_gauss 0.3250）。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 "$WRAP" -m spur_mpm.v2.scripts.run_r5_p2_temporal_budget \
  --predictions-dir "$PRED_CACHE" --write-final

# -----------------------------------------------------------------------------
# 10. Timing 推理效率与峰值显存基准（512 帧 × 512²，repeats=5，tile_xy=128） [DONE]
#     真实产物：timing.json（10 项全完结，device=cuda，--skip-structural）。
#     CPU 解析（cold=hot，秒/fps）：I0_linear 5.178/98.87、I0_psis_st 7.643/66.99、
#       I0_gauss 8.010/63.92（1×）；6× 4.651/110.09、7.154/71.57、7.492/68.34。
#     GPU 网络（cold/hot 秒 · fps · peak reserved GiB）：
#       UNet3D 92.452/87.993 · 5.54 · 1.22 GiB；T1 133.761/129.405 · 3.83 · 1.07 GiB；
#       T2 150.058/145.701 · 3.41 · 4.04 GiB；T0 191.805/187.482 · 2.67 · 4.56 GiB。
#     诚实边界：Neurofinder 真实帧率 6.75–8 Hz，神经模型 2.67–5.54 fps 为离线重建，
#     未达实时，不构成实机三光子实时加速证据。严格对照
#     runs_v2/r5_20261225/logs/launch_r5_gpu1_timing_then_static_v2.sh。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 "$WRAP" -m spur_mpm.v2.scripts.bench_r4_stage_timing \
  --device cuda --repeats 5 \
  --functional-max-frames 512 --functional-input-factors 1,6 --functional-network-factors 1 \
  --tile-xy 128 --overlap-xy 16 --skip-structural \
  --arms I0_linear_psis,I0_psis_st,I0_gauss_psis,unet3d_l1_psis_ky4,r5_t0_corrected,r5_t1_control,r5_t2_full \
  --out-json "$REPORTS_R5/timing.json"

# -----------------------------------------------------------------------------
# 11. 主表汇总与清单（CPU-only；含冻结 test_at_z3 主终点与逐文件协议审计） [DONE]
#     证据：metrics_per_movie.csv（240 行）、event_counts.csv（240 行）、
#           sampling_pairs.csv（40 行）、manifest.json、summary.md
#     通过 --archive-dir "$ARCHIVE_DIR" 从 /ssd2 归档目录读取全部 11 份 eval_*.json
#     （零 pending，n_ref=27,400 all_match=True），git 中仅保留轻量汇总与 eval_*.md。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 spur_mpm/v2/scripts/build_r5_master_tables.py \
  --reports-dir "$REPORTS_R5" --out-dir "$REPORTS_R5" --archive-dir "$ARCHIVE_DIR"

# -----------------------------------------------------------------------------
# 12. 论文 5 张主图与对应 source_data/*.csv（CPU-only，300 dpi） [DONE]
#     脚本：spur_mpm/v2/scripts/plot_r5_figures.py
#     产物：reports/v2/r5_20261225/figures/fig1_problem_and_method.png ..
#           fig5_event_trust_and_efficiency.png 与 reports/v2/r5_20261225/source_data/
#     --archive-dir 默认即 /ssd2/wjb/SPUR_MPM_v2_ssd2/r5_archives_20261225。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 spur_mpm/v2/scripts/plot_r5_figures.py --archive-dir "$ARCHIVE_DIR"
