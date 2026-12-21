"""Plot paired solver savings for the normal build, separately from NCU."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from run_a11_review import read

def plot(folder):
    faces={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family":next((s for s in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if s in faces),"sans-serif"),
                         "axes.unicode_minus":False,"font.size":11})
    data={(r["grid"],r["arm"]):r for r in read(folder/"release/summary.csv")}
    checks=read(folder/"correctness.csv")+read(folder/"tail.csv")
    tags=["W","R0C0","R0C1","R1C0","R1C1","L"]
    dark,ok,diag,grey="#183449","#007B72","#B05922","#486579"
    fig,axes=plt.subplots(1,3,figsize=(12.5,5.45))
    fig.subplots_adjust(left=.20,right=.975,bottom=.25,top=.72,wspace=.24)
    fig.text(.036,.90,"每个 SM 多驻留一个线程块，完整求解能快多少？",fontsize=20,color=dark,weight="bold")
    fig.text(.036,.82,"A100  /  普通 Release  /  每组预热 5 次、交错计时 10 次。正值表示比同批 A11 基线节省时间。",color=grey)
    for ax,grid in zip(axes,["256x256","600x600","1024x1024"]):
        n=grid.split("x")[0]
        ax.set_title(f"{n} × {n}    ·    基线 {float(data[grid,'B']['mean_ms']):.2f} ms",fontsize=11,color=dark,pad=10)
        ax.set_yticks(range(6),labels=["W   奇偶 Warp","R0C0   原寄存器预算","R0C1   加大共享内存","R1C0   限制寄存器","R1C1   两项同时改","L   分段重读"] if ax is axes[0] else [])
        ax.set_ylim(5.6,-.6)
        ax.axvline(0,color="#7790A0",linewidth=1)
        for i,t in enumerate(tags):
            r=data[grid,t]
            eligible=all(x["bitwise_state"]=="True" for x in checks if x["grid"]==grid and x["arm"]==t)
            v,lo,hi=[float(r[k]) for k in ("gain_ms","low_ms","high_ms")]
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],marker="o" if eligible else "D",markersize=6,
                        markerfacecolor=ok if eligible else "white",color=ok if eligible else diag,capsize=3,lw=1.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=dark,length=0,pad=6,labelsize=10)
        ax.grid(axis="y",alpha=.24)
        ax.set_axisbelow(True)
        ax.margins(x=.09)
        ax.set_xlabel("平均节省时间（ms）",color=grey,labelpad=8)
    fig.legend(handles=[Line2D([],[],marker="o",color=ok,label="所有数值检查逐位一致"),
                        Line2D([],[],marker="D",markerfacecolor="white",color=diag,label="存在末位差异，仅诊断")],
               loc="lower left",bbox_to_anchor=(.025,.064),frameon=False,ncol=2,labelcolor=dark)
    fig.text(.036,.035,"横线表示逐轮配对差的 95% t 区间，跨过 0 时无法确认收益。各图横轴刻度不同。",color=grey,fontsize=10)
    fig.savefig(folder/"release-comparison.png",dpi=155)
    plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    plot(p.parse_args().folder)
