"""Render the A11 time and bank-conflict comparisons from audited metrics."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


def plot(root):
    with (root/"padding-metrics.csv").open(encoding="utf-8") as f:
        data=list(csv.DictReader(f))
    lookup={(r["grid"],int(r["state_pad"]),int(r["flux_pad"])):r for r in data}
    widths=(0,1,2,4)
    sizes=("256x256","600x600","1024x1024")
    if len(data)!=48 or set(lookup)!={(g,s,f) for g in sizes for s in widths for f in widths}:
        raise ValueError("Expected the complete A11 matrix")
    fonts={f.name for f in font_manager.fontManager.ttflist}
    name=next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if f in fonts),None)
    plt.rcParams.update({"font.family":name or "DejaVu Sans","axes.unicode_minus":False})
    def label(zh,en):
        return zh if name else en
    fig,axes=plt.subplots(2,3,figsize=(12.8,8.4),dpi=150)
    fig.subplots_adjust(left=.083,right=.966,top=.802,bottom=.094,wspace=.22,hspace=.55)
    ink="#142e43"
    fig.text(.043,.938,label("共享内存补列对耗时和冲突的影响","Shared memory padding on A100"),
             fontsize=19,weight="bold",color=ink)
    fig.text(.043,.891,label("相对同档未补列配置，正值表示减少，负值表示增加。每行使用独立色阶。",
             "Change vs. S0F0. Positive means a reduction. Color scales differ by row."),
             fontsize=11,color="#435d70")
    cmap=LinearSegmentedColormap.from_list("delta",["#ac4722","#f5f7f8","#006c64"])
    for row,key in enumerate(("mean_ms","bank_conflicts")):
        def reduction(g,s,f):
            return 100*(1-float(lookup[g,s,f][key])/float(lookup[g,0,0][key]))
        limit=max(.1,max(abs(reduction(*idx)) for idx in lookup))
        fig.text(.043,.841 if row==0 else .433,
                 label("求解器耗时减少（%）","Solver time reduction (%)") if row==0 else
                 label("共享内存 Bank Conflict 次数减少（%）","Bank conflict reduction (%)"),
                 fontsize=12,weight="bold",color=ink)
        for col,g in enumerate(sizes):
            ax=axes[row,col]
            ax.set_title(g.replace("x"," × "),fontsize=12,color=ink,pad=7)
            ax.set(xlim=(0,4),ylim=(4,0))
            ax.set_xticks([.5,1.5,2.5,3.5],[f"F{v}" for v in widths])
            ax.set_yticks([.5,1.5,2.5,3.5],[f"S{v}" for v in widths])
            ax.tick_params(length=0,pad=5,colors=ink,labelsize=10)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i,s in enumerate(widths):
                for j,f in enumerate(widths):
                    r=lookup[g,s,f]
                    v=reduction(g,s,f)
                    ax.add_patch(Rectangle((j,i),1,1,facecolor=cmap(.5+.5*v/limit),ec="white",lw=2))
                    if row==0 and r["selected"]=="True":
                        ax.add_patch(Rectangle((j+.035,i+.05),.93,.90,fill=False,ec=ink,lw=2))
                    txt=(label("基准","Base") if s==f==0 else
                         (f"{v:+.2f}" if row==0 else f"{v:+.1f}"))
                    if abs(v)<(.005 if row==0 else .05) and s+f:
                        txt="0.00" if row==0 else "0.0"
                    if row==0 and r["eligible"]!="True":
                        txt+="*"
                    ax.text(j+.5,i+.5,txt,ha="center",va="center",fontsize=10.4,
                            color="white" if abs(v/limit)>.64 else ink)
    fig.text(.043,.021,label("S 为状态表补列数，F 为两张通量表各自的补列数。深色框为入选项，* 表示终态有低位差异，仅作诊断。",
             "S = state pad, F = flux pad. Outlined cells are selected. * = diagnostic only (non-bitwise)."),
             fontsize=10,color="#435d70")
    fig.savefig(root/"padding-comparison.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("round",type=Path)
    plot(p.parse_args().round)
