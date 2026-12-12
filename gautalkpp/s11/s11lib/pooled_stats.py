"""读数的复本汇总与合并行：bsum（Bonferroni 区间等）、rsum（ρ 的汇总）、pooled（各人行按人顺序拼接）、masks（某类词的事件行与对照行）。
read_s11 用；import 时不读盘。"""
import sys
from pathlib import Path
S8 = Path(__file__).resolve().parents[2] / 's8'
if str(S8) not in sys.path: sys.path.insert(0, str(S8))
import read_sem80 as RS                                                                    # noqa: E402  (import 时不读盘)

BONF_M = 14


def bsum(d, m_bonf=BONF_M):
    """复本向量（第 0 个 = 点估计）-> 点估计、Bonferroni 双侧区间、未校正 95%、自助标准误、点估计 − 2.91 × 标准误、双侧 p（另写；百分位与 p3sem.summ 同口径：去掉非有限复本）"""
    np = RS.np; d = np.asarray(d, float); b = d[1:]; b = b[np.isfinite(b)]; a = 2.5 / m_bonf; se = float(np.std(b, ddof=1)) if len(b) > 1 else None
    est = float(d[0])
    return dict(est=est, bonf_ci=[float(np.percentile(b, a)), float(np.percentile(b, 100 - a))] if len(b) else [None, None],
                ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None], se=se,
                est_minus_2p91se=(est - 2.91 * se) if se is not None else None, n_finite=int(len(b)), n_nonfinite=int(len(d) - 1 - len(b)), p=RS.PS.p_two_sided(d))


def rsum(bs):
    s = RS.PS.summ(bs); return dict(est=s['est'], ci95=s['ci'], se=s['se'], abs_rho_minus_1=abs(s['est'] - 1.0))


def pooled(PP, P):
    """compute() 的 PP（每人 rows / Xr / XG）按人顺序拼成合并后的行（与 compute 里 S37.Rows(SP) 的行序相同：每人的行连续、人按 P 顺序）。
    strata / cats 是逐行量，拼接即等于合并后重建的值；per = 人的序号（compute 的 PER）。另写的语句。"""
    np = RS.np; rows = [PP[p]['rows'] for p in P]
    return dict(cats=np.concatenate([r.cats for r in rows]), strata=np.concatenate([r.strata for r in rows]), per=np.repeat(np.arange(len(P)), [int(r.R) for r in rows]),
                Xr=np.concatenate([PP[p]['Xr'] for p in P]), XG={a: np.concatenate([PP[p]['XG'][a] for p in P], axis=1) for a in PP[P[0]]['XG']}, rows=rows)


def masks(cats, name):
    """r37_sem.py:62-63 Rows.masks（逐字语句，作用于拼接后的 cats）"""
    PS = RS.PS; return cats[:, PS.CATS.index(name)].copy(), ~cats.any(1)
