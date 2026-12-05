"""Generate compact vector paper figures from saved, verified report extracts.

Run from any directory with matplotlib 3.11.2. No training or scoring occurs.
The same verified values and muted palette are used in the presentation figures.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parent
BLUE, TEAL, INK, GRAY = '#557C9A', '#527F78', '#243746', '#667581'
PALE, MINT, RULE, OCHRE = '#EBF2F8', '#EBF4F1', '#CCD6DE', '#9A8053'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
    'ytick.labelsize': 7.5, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.edgecolor': RULE, 'xtick.color': GRAY, 'ytick.color': INK,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False,
    'axes.spines.right': False})


def read(name):
    return json.loads((ROOT / name).read_text())


def save(fig, number):
    for extension in ['pdf', 'svg', 'png']:
        fig.savefig(ROOT / f'figure_{number}.{extension}', dpi=300,
                    bbox_inches='tight', pad_inches=.025, facecolor='white')
    plt.close(fig)


def box(ax, x, y, w, h, label, fill=PALE, edge=BLUE, size=8):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=.8))
    ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=size)


def arrow(ax, a, b, color=INK, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8,
        lw=.8, color=color, linestyle='--' if dashed else '-'))


def draw_task(fig):
    ax=fig.add_axes([.01,.52,.98,.45]);ax.set(xlim=(0,10),ylim=(0,1));ax.axis('off')
    ax.text(0,.92,'(a) Forecasting task',weight='bold',fontsize=8)
    for i,label in enumerate(['t − 3','t − 2','t − 1']):
        box(ax,.12+i*.65,.28,.5,.42,label,'white')
        ax.plot([.12+i*.65,.62+i*.65],[.6,.6],color=BLUE,lw=.6)
    arrow(ax,(1.97,.49),(2.65,.49))
    ax.add_patch(Polygon([(2.7,.58),(2.83,.74),(2.94,.67),(3.05,.74),
        (3.18,.58),(3.1,.47),(3.04,.51),(3.04,.22),(2.83,.22),(2.83,.51),(2.77,.47)],
        fc=PALE,ec=BLUE,lw=.8))
    ax.text(2.94,.05,'Transfer',ha='center',fontsize=7)
    arrow(ax,(3.25,.49),(3.9,.49));box(ax,3.95,.28,1.05,.42,'Model')
    arrow(ax,(5.05,.49),(6.4,.49));ax.axvline(3.59,ymin=.18,ymax=.85,color=GRAY,ls='--',lw=.7)
    ax.text(3.59,.94,'Aug 1, 00 UTC',ha='center',fontsize=7)
    box(ax,6.45,.24,3.4,.5,'Count/game + yards/game\nGP auxiliary',MINT,TEAL)
    ax=fig.add_axes([.01,.05,.66,.4]);ax.set(xlim=(0,7),ylim=(0,3.3));ax.axis('off')
    ax.text(0,3.03,'(b) Forward evaluation',weight='bold',fontsize=8)
    for i,y in enumerate([2021,2022,2023,2024,2025]):ax.text(2.3+i,.0+2.4,str(y),ha='center',fontsize=7)
    for row,(label,n) in enumerate([('Dev. 2023',2),('Dev. 2024',3),('Final refit',4)]):
        y=1.65-row*.67;ax.text(0,y+.2,label,va='center',fontsize=7)
        for i in range(n+1):box(ax,1.88+i,y-.08,.84,.56,'Train' if i<n else 'Test' if n==4 else 'Val.',PALE if i<n else '#F7F2E9' if n==4 else MINT,RULE if i<n else OCHRE if n==4 else TEAL,6)
    ax=fig.add_axes([.73,.05,.26,.4]);ax.axis('off')
    ax.text(0,.92,'(c) 2025 coverage',weight='bold',fontsize=8)
    ax.text(0,.58,'592 predicted → 432 scored',fontsize=8)
    ax.text(0,.29,'159 unknown GP; 1 zero GP',fontsize=7,color=GRAY)


def figure_one():
    fig = plt.figure(figsize=(6.5, 1.62))
    draw_task(fig)
    save(fig, 1)


def draw_network(fig, first='a', second='b'):
    ax = fig.add_axes([.01, .01, .98, .98])
    ax.set(xlim=(0,10),ylim=(0,2.3));ax.axis('off')
    ax.text(0,2.13,f'({first}) Same-school pretraining → transfer fine-tuning',weight='bold')
    box(ax,.1,1.44,2.7,.46,'12,774 same-school rate pairs')
    arrow(ax,(2.85,1.67),(4.1,1.67));ax.text(3.47,1.28,'Pretrain',ha='center',fontsize=7,color=GRAY)
    box(ax,4.15,1.44,2.4,.46,'Pretrained player encoder');arrow(ax,(6.6,1.67),(7.15,1.67))
    box(ax,7.2,1.44,2.7,.46,'894 transfer rate pairs',MINT,TEAL)
    ax.text(6.85,1.28,'Fine-tune',ha='center',fontsize=7,color=GRAY)
    ax.text(0,1.02,f'({second}) Recurrent transfer network',weight='bold')
    for i in range(3):
        x=.15+i*1.1;box(ax,x,.42,.7,.34,'GRU');ax.text(x+.35,.85,['t − 3','t − 2','t − 1'][i],ha='center',fontsize=7)
        arrow(ax,(x+.35,.82),(x+.35,.77))
        if i<2:arrow(ax,(x+.72,.59),(x+1.08,.59))
    ax.text(1.6,.19,'Shared weights, 48 units',ha='center',fontsize=7,color=GRAY)
    arrow(ax,(3.07,.59),(3.72,.59));ax.text(3.5,.86,'+ position',ha='center',fontsize=7)
    box(ax,3.77,.42,1.12,.34,'Fusion',MINT,TEAL);arrow(ax,(4.94,.59),(5.55,.59))
    box(ax,5.6,.33,1.8,.52,'QB / RB / WR / TE\nheads','white',TEAL,7)
    arrow(ax,(7.45,.59),(7.95,.59));box(ax,8,.33,1.9,.52,'Count/G, yards/G\nGP auxiliary',MINT,TEAL,7)
    ax.text(4.3,.02,'Destination t − 1 → MLP',ha='center',fontsize=7,color=OCHRE)
    arrow(ax,(4.3,.17),(4.3,.41),OCHRE,True)

def figure_two():
    fig = plt.figure(figsize=(6.5, 1.62))
    draw_network(fig)
    save(fig, 2)


def figure_overview():
    fig = plt.figure(figsize=(6.5, 3.24))
    task, network = fig.subfigures(2, 1, hspace=0)
    draw_task(task)
    draw_network(network, 'd', 'e')
    save(fig, 'overview')


def forest(ax, rows, labels, title, xlabel, limits=(-.06,.02)):
    n=len(rows)
    for i,row in enumerate(rows):
        y=n-1-i
        for group,color,marker,offset in [('athlete',BLUE,'o',.10),('destination',TEAL,'s',-.10)]:
            g=row['groups'][group];lo,hi=g['interval'];m=g['difference']
            ax.errorbar(m,y+offset,xerr=[[m-lo],[hi-m]],fmt=marker,color=color,
                ms=3.3,lw=1.1,capsize=0)
    ax.axvline(0,color=RULE,ls='--',lw=.8)
    ax.set(xlim=limits,ylim=(-.48,n-.5),yticks=range(n),yticklabels=labels[::-1],xlabel=xlabel)
    ax.set_title(title,loc='left',weight='bold',pad=8)
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=5)
    ax.set_xticks([-.06,-.04,-.02,0,.02] if limits[0]==-.06 else [-.04,-.02,0,.02])


def legend(fig):
    fig.legend([Line2D([],[],color=BLUE,marker='o',lw=1,ms=3),Line2D([],[],color=TEAL,marker='s',lw=1,ms=3)],
        ['Athlete-cluster 95% CI','Destination-school-cluster 95% CI'],
        loc='upper center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=7)


def figure_three():
    data=read('figure_3_sequence_data.json');fig,axs=plt.subplots(1,2,figsize=(6.5,1.75))
    fig.subplots_adjust(left=.13,right=.99,bottom=.25,top=.72,wspace=.7)
    for ax,context,title in zip(axs,['player','destination'],['(a) Player-only','(b) With destination']):
        rows=[r for r in data['rows'] if r['context']==context]
        forest(ax,rows,['Scratch','Pretrained'],title,'Δ S (GRU − MLP)')
    legend(fig);save(fig,3)


def figure_four():
    data=read('figure_4_pretraining_data.json');fig,axs=plt.subplots(1,2,figsize=(6.5,1.9))
    fig.subplots_adjust(left=.20,right=.99,bottom=.24,top=.72,wspace=.95)
    labels=['MLP, player','MLP, destination','GRU, player','GRU, destination']
    forest(axs[0],data['pretraining'],labels,'(a) Pretraining, 3-setting search','Δ S (pretrained − scratch)')
    forest(axs[1],data['tuning'],['Player-only','Destination'],'(b) Later GRU tuning, 12 settings','Δ S (tuned − original pretrained)')
    legend(fig);save(fig,4)


def figure_five():
    data=read('figure_5_test_data.json');fig,axs=plt.subplots(1,2,figsize=(6.5,2.0))
    fig.subplots_adjust(left=.20,right=.99,bottom=.24,top=.73,wspace=1.2)
    ax=axs[0];labels=['Player GRU*','Player tree†','Destination GRU','Destination tree','Persistence']
    for i,m in enumerate(data['models']):
        color=GRAY if m['key']=='persistence' else TEAL if m['key'] in ['secondary','tree_destination'] else BLUE
        ax.plot(m['score'],4-i,'o',color=color,ms=4)
        ax.annotate(f"{m['score']:.4f}",(m['score'],4-i),xytext=(5,0),textcoords='offset points',va='center',fontsize=7,color=color)
    ax.set(yticks=range(5),yticklabels=labels[::-1],xlim=(.67,.91),ylim=(-.5,4.5),xlabel='S (lower is better)')
    ax.set_title('(a) Frozen model lineup',loc='left',weight='bold',pad=8)
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    forest(axs[1],data['comparisons'],['GRU − tree','Destination − player\n(GRU)','Destination − player\n(tree)'],
        '(b) Declared paired contrasts','Δ S (first − second)',(-.04,.02))
    legend(fig);save(fig,5)


def figure_six():
    data=read('figure_6_test_data.json');fig,axs=plt.subplots(2,4,figsize=(6.5,2.55))
    fig.subplots_adjust(left=.13,right=.99,bottom=.17,top=.88,hspace=.75,wspace=1.2)
    specs=[('QB','Attempts/G','Pass yards/G',15,100),('RB','Carries/G','Rush yards/G',8,40),
        ('WR','Receptions/G','Rec. yards/G',2,25),('TE','Receptions/G','Rec. yards/G',1,12)]
    for i,item in enumerate(data['positions']):
        row,col=divmod(i,2)
        for t,target in enumerate(['count_mae','yards_mae']):
            ax=axs[row,col*2+t];vals=[m[target] for m in item['models']]
            ax.barh([2,1,0],vals,height=.42,color=[BLUE,TEAL,'#9BA5AE'])
            maximum=specs[i][3+t];ax.set(xlim=(0,maximum),ylim=(-.5,2.5))
            ax.set_yticks([2,1,0],['GRU','Tree','Persistence'] if t==0 else ['','',''])
            ax.set_title(specs[i][1+t],fontsize=7.5,pad=5)
            ax.set_xticks([0,maximum/2,maximum]);ax.tick_params(axis='y',length=0,labelsize=6.5)
            ax.spines['left'].set_visible(False)
            for y,v in zip([2,1,0],vals):
                ax.text(v+maximum*.035,y,f'{v:.2f}' if t==0 else f'{v:.1f}',va='center',fontsize=6.5)
        axs[row,col*2].text(-.52,1.30,f"({'abcd'[i]}) {item['position']} (n={item['n']})",transform=axs[row,col*2].transAxes,fontsize=8,weight='bold')
    save(fig,6)


if __name__=='__main__':
    for draw in [figure_one,figure_two,figure_overview,figure_three,figure_four,figure_five,figure_six]:draw()
    print('Wrote Figures 1–6 as PDF, SVG and PNG')
