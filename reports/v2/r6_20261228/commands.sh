#!/usr/bin/env bash
# =============================================================================
# SPUR-MPM v2 · R6 完整复现命令集（物理域根治、稳健时间 LOO 锚定、25% 等扫描行预算
# 与功能保真闭环，2026-12-28–29）
# =============================================================================
# 基线：branch `spur-mpm-v2`；R5 终版 `505f35d`；R6 审阅综合 `reports/v2/r6_20261228/review.md`
#       （审阅基线 `87986b3`）；R6 实现 `6a990fa`（Q1/Q2/Q3 修复与统一评分）、
#       `67df7e8`（P 等行预算解析实验与三光子回放 CLI）。
# 主表与汇总：reports/v2/r6_20261228/summary.md（由 build_r6_master_tables.py 自动生成）
# F4 dev FROC（14 臂×19 点，冻结 sigma=0.8）：复用 ./dev_froc_raw_roi0.json（含 --build-dev-froc 一键纯 CPU 重算 I0_gauss_psis 1x/6x）；
# 重算 F4 dev FROC + 校验/生成主表：
#   env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 python3 -m spur_mpm.v2.scripts.build_r6_master_tables --out-dir reports/v2/r6_20261228 --build-dev-froc
# 生成/校验主表（严格读取并校验 266/266 算术守恒与冻结 sigma=0.8）：
#   env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 python3 -m spur_mpm.v2.scripts.build_r6_master_tables --out-dir reports/v2/r6_20261228
# 真实启动脚本归档：runs_v2/r6_20261228/logs/launch_r6_*.sh
#
# 【算力与纪律】
#   - 当前机器 MUSE_new 物理 GPU 0/1/2 可用（旧故障 GPU 2 已移除，现 GPU 2 = 原 GPU 3）；
#     共享卡，严禁干扰其他进程；大模型权重、训练 run、评估 JSON 与预测缓存落 /ssd2。
#   - CPU-only 脚本一律显式 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 并 taskset 绑核；
#     不使用变量展开启动环境变量赋值（避免 shell 词法拆分与不可复现）。
#   - 主评估窗 5 部测试片各 [0,1600)（00.08 开发段 [0,1600) 与校准段 [1700,3336) 严格分离）。
#   - 统一 R6 协议：--dark-b0-mode border_p1_nonneg --tile-xy 128 --overlap-xy 16
#     --noise-estimation blind_obs --eval-native-at-all-factors --matcher optimal；
#     统一物理域 raw_roi0（F_pix = scale*mu + offset，不减 dark_b0；ROI 无偏有符号均值后
#     轨迹非负截断；逐 ROI P20 作 F0；冻结参考目录共享 f0_floor = max(1e-4, 0.05*median_ROI(|F0_ref|))）；
#     主终点为冻结 raw-ADU 参考事件目录 z=3 等精度召回（1-to-1 optimal 匹配，±250 ms 容差）。
#   - 本文件为按真实执行记录整理的复现脚本，不保证单次自上而下无干预连续跑完。
#
# 【完成状态（2026-12-29 终版落盘）】
#   DONE : Stage 1（Q1 域审计 792 行 + Q2 93 项门控（90 PASS + 3 旧公式预期 FAIL）+ P 解析等行预算 + A 三光子回放 CLI）；
#          Stage 2（T1R/T2R 配对重训 4000 upd，15/15 份 eval_r6_*.json 零 pending + timing.json）；
#          Stage 3（TYX-S/M/U 下游表、P 神经恢复臂、主表 245 行/40 配对行、4 主图 + 2 补充图、
#          全仓 pytest 361 passed, 0 failed, 0 xfailed、run_phase0_check 4/4 PASS、SHA256SUMS 90 项）。
# =============================================================================

set -euo pipefail
cd /ssd1/wjb/SPUR-MPM

# -----------------------------------------------------------------------------
# 0. 公共路径（runs_v2/r6_20261228 为相对路径符号链接，指向 /ssd2 真实目录）
# -----------------------------------------------------------------------------
export REPORTS_R6=reports/v2/r6_20261228
export CACHE_V2=/ssd2/wjb/SPUR_MPM_v2_ssd2
export R6_PRED="$CACHE_V2/r6_pred_cache_20261228"
export R6_EVAL_JSONS="$CACHE_V2/r6_eval_jsons_20261228"
export RUNS_R6=runs_v2/r6_20261228
export WRAP="$RUNS_R6/logs/run_with_thp_off.py"
# 显式建立评估 JSON 归档软链（幂等）：
ln -sfn "$R6_EVAL_JSONS" "$REPORTS_R6/eval_jsons_ssd2"
# /ssd2 大文件约定：
#   $R6_PRED/{ky2,ky4,ky8}/   Stage 2 全片预测缓存（NPZ；ky4 同时保存拼接前融合模式与校准事件）
#   $R6_PRED/{previews,resume}/  评估分窗预览与断点续评缓存
#   $R6_EVAL_JSONS/           15 份 eval_r6_*.json 原始大 JSON（~数百 MiB 级，已移出 git），
#                             在 reports/v2/r6_20261228/ 下以同名符号链接接入主表与绘图脚本
#   $CACHE_V2/r5_pred_cache_20261225/ky4/  R5 旧预测缓存（仅用于 Q1 重评分桥接，不用于 R6 主表）
#   runs_v2/r6_20261228/ -> $CACHE_V2/r6_runs_20261228/  （T1R/T2R 权重、日志与 resume）
#   小文件（CSV/MD/JSON 元数据/图 PNG+PDF/source_data）留在 reports/v2/r6_20261228/ 纳入 git。

# =============================================================================
# STAGE 1 · CPU-only 闭环修复与诊断（0 GPU）
# =============================================================================

# -----------------------------------------------------------------------------
# 1.1 Q1 物理域 / dark_b0 / 冻结参考目录审计（CPU-only）
#     产物：domain_audit.csv（792 行）、catalog_manifest.json、r5_to_r6_rescore.csv（360 行）、
#           q1_audit.md
#     铁证：03.00 6× 旧 border_p1 dark_b0 = -8098.03 ADU → R6 border_p1_nonneg = 0.0，
#           消除 +8098 ADU 双负相加与盲估 read_var=0 坍缩；统一 raw_roi0 主域 + signed/raw_pix0 敏感性。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_r6_q1_domain_audit \
  --reports-dir "$REPORTS_R6" --rebuild-manifest

# -----------------------------------------------------------------------------
# 1.2 Q2 稳健时间留一锚定 v2_r6_temporal_loo 双门控回归（CPU-only）
#     产物：anchor_regression.csv（93 行）、anchor_regression_summary.json、q2_anchor.md
#     结果：硬门控 71/71 PASS + 额外稳健性 19/19 PASS = 90/93；仅 3 行 OLD_draft_no_deadzone_*
#           旧公式诊断（-90.13% / -45.69% / -31.47% 偏差）照旧失败并如实保留。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_r6_q2_anchor_regression \
  --out-dir "$REPORTS_R6"

# -----------------------------------------------------------------------------
# 1.3 P 25% 等扫描行预算三点分配解析基线（CPU-only，零泄露）
#     产物：budget_per_phase.csv（570 行）、budget_paired.csv（290 行）、
#           budget_paired_diffs.csv（4130 行）、budget_froc.csv（2470 行）、
#           budget_strata.csv（580 行）、budget_meta.json、p_budget.md
#     分配：P-A (ky1,kt4, 4 起点) / P-B (ky2,kt2, 2 起点, 已采帧 j%2 奇偶行) /
#           P-C (ky4,kt1, [0,2,1,3] 行相位轮换，另附 P-C-static 固定相位敏感性)
#     物理前提：同 6× 噪声等行数对应定驻留/多平面分时扫描或 25% 占空比消隐，
#           不是 4× 连续积分曝光；P-C 承担 4× 帧切换/Y 回扫开销（不宣称实机加速）。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_r6_p_budget \
  --out-dir "$REPORTS_R6"

# -----------------------------------------------------------------------------
# 1.4 A 三光子应用接口（元数据校验 + 2P 替代小切片端到端烟雾，CPU-only）
#     产物：three_photon_readiness.md、three_photon_smoke/{pred_mu_adu.npy,pred_std_adu.npy,
#           obs_mask.npy,replay_summary.json,metadata_validation.json}
#     边界：未采集任何真实三光子数据，全部实测字段「待采集」；烟雾标签
#           PROXY_2P_SMOKE_NOT_3P_DATA，不构成三光子迁移性能证据，不预留空白三光子主图。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_r6_three_photon_replay \
  --validate-metadata reports/v2/r5_20261225/three_photon_fields.csv \
  --proxy-smoke --ky 4 --pattern psis \
  --checkpoint runs_v2/r5_20261225/r5_t0_corrected_ad_recon_pg_dc__s0/best.pt \
  --out-dir "$REPORTS_R6/three_photon_smoke"

# =============================================================================
# STAGE 2 · GPU 精简执行：T1R/T2R 配对重训、15 份统一评估与计时（GPU 0/1/2）
# =============================================================================

# -----------------------------------------------------------------------------
# 2.1 T1R / T2R 严格配对重训（各 4000 有效更新，grad_accum=8，bf16，seed=0）
#     采样清单：ky_choices=[4,4,4,2,8]（3:1:1）、ky=4 内 75% PSIS / 25% Static、
#     dist_map_mode=physical_um、low_photon_reductions=[1,4,6,10]；
#     T1R：dc_mode=none、func_loss_weight=0.0（强预训练对照）；
#     T2R：v2_r6_temporal_loo 锚定 + AnatomyDinoGatedMix + pg_soft + 功能损失；
#     选优：train.py 峰时刻对齐 val_peak_fidelity（t_gt=argmax(gt)），update < 800 禁刷 best；
#     实测 T2R best.pt@u=1600（val_joint 0.3846）vs last.pt@u=4000，6× ky=4 测试
#     Event F1 0.3635 > 0.3447（+0.0188，5/5 片）；T1R best.pt@u=1200。
#     产出：$RUNS_R6/r6_t1r_control__s0/ 与 $RUNS_R6/r6_t2r_full__s0/
#           （best.pt / last.pt / resume.pt / summary.json / val_log.jsonl）。
#     命令记录（GPU 0/1，非 CPU-only；此处仅存档，不在 CPU 批处理中执行）：
#       env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
#         PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 8-15 \
#         python3 "$WRAP" -m spur_mpm.v2.train \
#         --config spur_mpm/configs/v2/r6_t1r_control.yaml --resume
#       env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
#         PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-7 \
#         python3 "$WRAP" -m spur_mpm.v2.train \
#         --config spur_mpm/configs/v2/r6_t2r_full.yaml --resume
#     T3 第三臂按预注册门控维持 0 次不加训（不凭主观追加，不在测试集挑臂）。
# -----------------------------------------------------------------------------

# 公共评估函数（显式 env + taskset；统一 R6 协议；JSON 归档 /ssd2 并软链回 reports）
run_eval_gpu() {
  local gpu="$1"; local tag="$2"; local outbase="$3"; shift 3
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      taskset -c 0-15,32-47 python3 "$WRAP" -m spur_mpm.v2.scripts.eval_neurofinder_phase2 \
    --runs-dir runs_v2/phase2_neurofinder \
    --photon-factors 1,6 --max-frames 1600 --dev-frames 1600 \
    --calib-start 1700 --dev-fit-frames 0 \
    --tile-xy 128 --overlap-xy 16 \
    --noise-estimation blind_obs --dark-b0-mode border_p1_nonneg \
    --eval-native-at-all-factors --matcher optimal \
    --preview-dir "$R6_PRED/previews/$tag" \
    --resume-dir "$R6_PRED/resume/$tag" \
    --out-json "$R6_EVAL_JSONS/$outbase.json" \
    --out-md "$REPORTS_R6/$outbase.md" \
    "$@"
  ln -sfn "$R6_EVAL_JSONS/$outbase.json" "$REPORTS_R6/$outbase.json"
}

# -----------------------------------------------------------------------------
# 2.2 15 份统一评估（全部 BF16 128/16 + border_p1_nonneg，零 pending）
#     2.2.1 ky=4 主格 + 解析基线 + T0 复推（含拼接前 4 路融合与 ky4 预测缓存）
# -----------------------------------------------------------------------------
run_eval_gpu 2 t0_analytic_ky4 eval_r6_t0_analytic_ky4 --ky 4 \
  --arms I0_linear_psis,I0_psis_st,I0_gauss_psis,I0_static,I0_gauss_static,unet3d_l1_psis_ky4,r5_t0_corrected \
  --save-fusion-modes --dump-pred-dir "$R6_PRED/ky4" --dump-full-video --dump-calib-events

#     T0 6× 旧 border_p1 桥接对照（隔离单列，绝不并入主协议）
run_eval_gpu 2 t0_bridge_p1_6x_ky4 eval_r6_t0_bridge_p1_6x_ky4 --ky 4 \
  --photon-factors 6 --dark-b0-mode border_p1 --arms r5_t0_corrected

#     T1R / T2R ky=4（T2R 保存融合模式与预测缓存，供 M/U 下游与 P 神经恢复臂使用）
run_eval_gpu 1 t1r_ky4 eval_r6_t1r_ky4 --ky 4 --arms r6_t1r_control \
  --dump-pred-dir "$R6_PRED/ky4" --dump-full-video --dump-calib-events

run_eval_gpu 0 t2r_ky4 eval_r6_t2r_ky4 --ky 4 --arms r6_t2r_full \
  --save-fusion-modes --dump-pred-dir "$R6_PRED/ky4" --dump-full-video --dump-calib-events

#     2.2.2 best/last 与 static 断点（T1R/T2R）
run_eval_gpu 1 t1r_last_ky4 eval_r6_t1r_last_ky4 --ky 4 --arms r6_t1r_control_last
run_eval_gpu 0 t2r_last_ky4 eval_r6_t2r_last_ky4 --ky 4 --arms r6_t2r_full_last
run_eval_gpu 0 t2r_static_ky4 eval_r6_t2r_static_ky4 --ky 4 --arms r6_t2r_full_static

#     2.2.3 ky=2 与 ky=8（解析 + T0 + T1R + T2R）
run_eval_gpu 2 analytic_ky2 eval_r6_analytic_ky2 --ky 2 \
  --arms I0_linear_psis,I0_psis_st,I0_gauss_psis
run_eval_gpu 2 analytic_ky8 eval_r6_analytic_ky8 --ky 8 \
  --arms I0_linear_psis,I0_psis_st,I0_gauss_psis

run_eval_gpu 2 t0_ky2 eval_r6_t0_ky2 --ky 2 --arms r5_t0_corrected
run_eval_gpu 2 t0_ky8 eval_r6_t0_ky8 --ky 8 --arms r5_t0_corrected

run_eval_gpu 1 t1r_ky2 eval_r6_t1r_ky2 --ky 2 --arms r6_t1r_control
run_eval_gpu 1 t1r_ky8 eval_r6_t1r_ky8 --ky 8 --arms r6_t1r_control

run_eval_gpu 0 t2r_ky2 eval_r6_t2r_ky2 --ky 2 --arms r6_t2r_full
run_eval_gpu 2 t2r_ky8 eval_r6_t2r_ky8 --ky 8 --arms r6_t2r_full

# -----------------------------------------------------------------------------
# 2.3 Timing 推理效率与峰值显存基准（GPU 2，512 帧 × 512²，repeats=5，tile_xy=128）
#     产物：timing.json（7 个基础臂 / 10 条计时记录，border_p1_nonneg，device=cuda/cpu）
#     诚实边界：神经臂 T0 3.21 / T1R 3.06 / T2R 2.60 fps（UNet3D 6.78 fps），
#               未达 Neurofinder 6.75–8 Hz 实时，不构成实机在线加速证据。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 24-31 \
  python3 "$WRAP" -m spur_mpm.v2.scripts.bench_r4_stage_timing \
  --device cuda --repeats 5 --functional-max-frames 512 \
  --tile-xy 128 --overlap-xy 16 --dark-b0-mode border_p1_nonneg \
  --skip-structural \
  --arms I0_linear_psis,I0_psis_st,I0_gauss_psis,unet3d_l1_psis_ky4,r5_t0_corrected,r6_t1r_control,r6_t2r_full \
  --out-json "$REPORTS_R6/timing.json"

# =============================================================================
# STAGE 3 · CPU 汇总、下游表、终版图与质量门
# =============================================================================

# -----------------------------------------------------------------------------
# 3.1 TYX-S 胞体结构 / M 拼接前 4 路融合 / U 不确定性与事件风险（CPU-only）
#     产物：structure.csv（80 行）、fusion.csv（80 行）、uncertainty.csv（748 行）、
#           downstream_s_m_u.md
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_r6_downstream_s_m_u \
  --pred-cache-dir "$R6_PRED/ky4" --out-dir "$REPORTS_R6" --workers 5

# -----------------------------------------------------------------------------
# 3.2 P 神经恢复臂接入（同 6× 噪声、同一冻结 raw-ADU 参考目录；CPU-only）
#     解析与神经两类臂全量在同窗 [3,1597) 同冻结目录 SHA 下独立重算并重写 p_budget.md；
#     与全窗 1600 帧 eval JSON 交叉对照 max|ΔF1| = 0.007662。
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_r6_p_budget \
  --out-dir "$REPORTS_R6" --neural-pred-dir "$R6_PRED/ky4" --workers 8

# -----------------------------------------------------------------------------
# 3.3 主表汇总与清单（CPU-only）
#     产物：metrics_per_movie.csv（245 行）、event_counts.csv（245 行）、froc.csv（4655 行）、
#           sampling_pairs.csv（40 行）、matched_operating_points.csv（33 行）、
#           manifest.json（15/15 done, 0 pending, 20/20 stages done）、summary.md
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.build_r6_master_tables \
  --reports-dir "$REPORTS_R6" --out-dir "$REPORTS_R6"

# -----------------------------------------------------------------------------
# 3.4 论文 4 主图 + 2 补充图与 source_data/*.csv（CPU-only，300 dpi）
#     产物：figures/fig1_problem_and_mechanism.{png,pdf}
#           figures/fig2_equal_line_budget.{png,pdf}
#           figures/fig3_calcium_fidelity_and_soma.{png,pdf}
#           figures/fig4_operating_envelope_and_bounds.{png,pdf}
#           figures/supp_fig1_q1_q2_diagnostics.{png,pdf}
#           figures/supp_fig2_fusion_uncertainty_timing.{png,pdf}
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.plot_r6_figures \
  --reports "$REPORTS_R6" --pred-cache "$R6_PRED/ky4" \
  --nf-npy "$CACHE_V2/neurofinder_npy"

# -----------------------------------------------------------------------------
# 3.5 质量门与归档完整性核验（CPU-only）
#     全仓单测：361 passed, 0 failed, 0 xfailed
#     run_phase0_check：4/4 PASS
#     SHA256SUMS.txt：90 项校验通过（覆盖终版 CSV/MD/图与 source_data）
# -----------------------------------------------------------------------------
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m pytest spur_mpm/v2/tests -q

env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 taskset -c 0-15,32-47 \
  python3 -m spur_mpm.v2.scripts.run_phase0_check

( cd "$REPORTS_R6" && sha256sum -c SHA256SUMS.txt )
