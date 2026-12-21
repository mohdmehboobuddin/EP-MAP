from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Ellipse, Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.gridspec import GridSpec
from matplotlib.text import Text
from scipy.stats import gamma
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build'
SRC = ROOT / 'results' / 'figure_inputs'
MAIN = OUT / 'figures' / 'main'
SUP = OUT / 'figures' / 'supplementary'
MAIN.mkdir(parents=True, exist_ok=True); SUP.mkdir(parents=True, exist_ok=True)

COL = {'enh':'#009E73','prom':'#0072B2','primed':'#8E5EA2','chrom':'#667784',
       'cohesin':'#E69F00','tf':'#CC79A7','coact':'#F28E2B','pol':'#454B52',
       'rna':'#D55E00','navy':'#24577A','teal':'#009E73','light':'#E8EEF3',
       'grey':'#4B5563','text':'#202124','grid':'#E5E9ED','white':'#FFFFFF'}
plt.rcParams.update({'font.family':'Arial','font.size':8.2,'axes.labelsize':9,
 'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'svg.fonttype':'none',
 'pdf.fonttype':42,'ps.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white',
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':COL['text'],
 'text.color':COL['text'],'axes.labelcolor':COL['text'],'xtick.color':COL['text'],
 'ytick.color':COL['text']})

def panel(ax, letter):
    ax.text(-.10,1.03,letter,transform=ax.transAxes,ha='left',va='bottom',
            fontsize=11.5,fontweight='bold',clip_on=False)

def export(fig, stem, folder, legend=None):
    # Explicit layout margins are used for all multi-axis layouts. tight_layout
    # is intentionally avoided because it can move shared-column annotations.
    if legend: fig.legend(**legend)
    fig.canvas.draw()
    # Ensure small labels remain legible when the vector figure is placed at
    # 159.2 mm. At the widest export (<=180 mm), 9.2 pt remains >=8.1 pt.
    for artist in fig.findobj(match=Text):
        if artist.get_text().strip() and artist.get_fontsize() < 9.2:
            artist.set_fontsize(9.2)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer(); tight=fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
    text_items=[]
    for artist in fig.findobj(match=Text):
        if not artist.get_visible() or not artist.get_text().strip(): continue
        bb=artist.get_window_extent(renderer)
        if bb.width>0 and bb.height>0:
            text_items.append((artist,bb))
    outside=[]; overlaps=[]
    for artist,bb in text_items:
        if bb.x0<tight.x0-1 or bb.y0<tight.y0-1 or bb.x1>tight.x1+1 or bb.y1>tight.y1+1:
            outside.append((artist.get_text(),tuple(round(x,1) for x in bb.extents),tuple(round(x,1) for x in tight.extents)))
    for i,(a,ba) in enumerate(text_items):
        for b,bb in text_items[i+1:]:
            ix=max(0,min(ba.x1,bb.x1)-max(ba.x0,bb.x0));iy=max(0,min(ba.y1,bb.y1)-max(ba.y0,bb.y0))
            inter=ix*iy;den=min(ba.width*ba.height,bb.width*bb.height)
            if den and inter/den>.03 and a.get_text()!=b.get_text():
                overlaps.append((a.get_text(),b.get_text(),round(inter/den,3)))
    layout_rows.append({'figure_id':stem,'visible_text_count':len(text_items),'minimum_font_pt':min((a.get_fontsize() for a,_ in text_items),default=0),'outside_tight_bbox':len(outside),'overlap_candidates':len(overlaps),'overlap_details':repr(overlaps[:30])})
    if outside: print(f'BBOX DIAGNOSTIC {stem}: {ascii(outside)}')
    fig.savefig(folder/(stem+'.svg'),bbox_inches='tight',facecolor='white')
    fig.savefig(folder/(stem+'.pdf'),bbox_inches='tight',facecolor='white')
    for dpi in (500,600):
        p=folder/f'{stem}_{dpi}dpi.png'
        fig.savefig(p,dpi=dpi,bbox_inches='tight',facecolor='white')
        with Image.open(p) as im:
            rgb=im.convert('RGB'); rgb.save(p,dpi=(dpi,dpi))
    plt.close(fig)

layout_rows=[]

def smooth_curve(ax, verts, color, lw=5, z=2):
    codes=[MplPath.MOVETO]+[MplPath.CURVE4]*(len(verts)-1)
    ax.add_patch(PathPatch(MplPath(verts,codes),fill=False,lw=lw,
                           edgecolor=color,capstyle='round',joinstyle='round',zorder=z))

def f1():
    fig=plt.figure(figsize=(6.85,4.65)); gs=fig.add_gridspec(2,2,left=.07,right=.98,top=.97,bottom=.07,wspace=.34,hspace=.32)
    a=fig.add_subplot(gs[0,0]); b=fig.add_subplot(gs[0,1]); c=fig.add_subplot(gs[1,0]); d=fig.add_subplot(gs[1,1])
    for ax,L in zip((a,b,c,d),'ABCD'): panel(ax,L)
    # A: genomic coordinate map
    a.set_xlim(0,1);a.set_ylim(0,1);a.axis('off')
    a.text(.5,.90,'Genomic separation',ha='center',fontsize=9.5,fontweight='bold')
    a.plot([.10,.90],[.50,.50],color=COL['chrom'],lw=4,solid_capstyle='round')
    a.add_patch(FancyBboxPatch((.22,.41),.12,.18,boxstyle='round,pad=.015',fc=COL['enh'],ec='white',lw=1.3,zorder=3))
    a.add_patch(FancyBboxPatch((.66,.41),.12,.18,boxstyle='round,pad=.015',fc=COL['prom'],ec='white',lw=1.3,zorder=3))
    a.text(.28,.68,'Enhancer',ha='center',color=COL['enh'],fontsize=9)
    a.text(.72,.68,'Promoter',ha='center',color=COL['prom'],fontsize=9)
    a.add_patch(FancyArrowPatch((.28,.32),(.72,.32),arrowstyle='<->',mutation_scale=12,lw=1.25,color=COL['grey']))
    a.text(.5,.20,'Genomic distance',ha='center',fontsize=8.5)
    a.text(.90,.55,'→',ha='center',va='center',color=COL['grey'],fontsize=13)
    # B: continuous loop and cohesin at the extrusion point
    b.set_xlim(0,1);b.set_ylim(0,1);b.axis('off')
    b.text(.5,.90,'Loop extrusion',ha='center',fontsize=9.2,fontweight='bold')
    # one continuous path: left arm, arch, right arm, cohesin threaded at the base
    verts=[(.08,.73),(.22,.73),(.27,.52),(.34,.35),(.43,.25),(.50,.23),(.57,.25),(.66,.35),(.73,.52),(.78,.73),(.92,.73)]
    # use cubic path with smoothed loop as single line
    p=MplPath([verts[0],(.17,.73),(.22,.73),verts[1],(.28,.55),(.30,.42),verts[3],(.42,.25),(.47,.23),verts[5],(.53,.23),(.58,.25),verts[7],(.70,.42),(.72,.55),verts[8],(.78,.73),(.83,.73),verts[9],verts[10]],
              [MplPath.MOVETO]+[MplPath.CURVE4]*18+[MplPath.LINETO])
    b.add_patch(PathPatch(p,fill=False,lw=4.4,edgecolor=COL['chrom'],capstyle='round',zorder=1))
    # cohesin ring at the loop base, surrounding the continuous fibre
    b.add_patch(Ellipse((.5,.27),.19,.17,facecolor='none',edgecolor=COL['cohesin'],lw=4,zorder=3))
    b.add_patch(Ellipse((.5,.27),.11,.095,facecolor='none',edgecolor=COL['cohesin'],lw=1.6,zorder=3))
    b.text(.5,.10,'cohesin',ha='center',color=COL['grey'],fontsize=8.3)
    for x,color,label,yy in [(.34,COL['enh'],'E',.49),(.66,COL['prom'],'P',.49)]:
        b.add_patch(Circle((x,yy),.035,color=color,zorder=4));b.text(x,yy+.09,label,ha='center',color=color,fontweight='bold',fontsize=10)
    for x0,x1 in [(.455,.36),(.545,.64)]:
        b.add_patch(FancyArrowPatch((x0,.30),(x1,.48),arrowstyle='-|>',mutation_scale=11,lw=1.5,color=COL['cohesin'],zorder=5))
    # C: exact nonnegative gamma examples
    x=np.linspace(0,360,800); shapes=[2,10];scales=[50,10]; colors=[COL['prom'],COL['rna']]
    for sh,sc,col,lab in zip(shapes,scales,colors,['Broad','Narrow']):
        y=gamma.pdf(x,a=sh,scale=sc); prob=float(gamma.cdf(70,a=sh,scale=sc))
        c.plot(x,y,color=col,lw=2.0,label=f'{lab}: P(r < 70 nm) = {prob:.2f}')
        c.fill_between(x,y,where=x<=70,color=col,alpha=.14)
    c.axvline(70,color=COL['grey'],ls='--',lw=1.2);c.axvline(100,color='#111111',ls=':',lw=1.2)
    c.set(xlim=(0,350),ylim=(0,.021),xlabel='Illustrative separation (nm)',ylabel=r'Probability density (nm$^{-1}$)')
    c.set_yticks(np.arange(0,.021,.005))
    c.grid(axis='y',color=COL['grid'],lw=.5)
    c.legend(handles=[Line2D([0],[0],color=COL['prom'],lw=2,label='Broad, P(r<70)=0.41'),
                      Line2D([0],[0],color=COL['rna'],lw=2,label='Narrow, P(r<70)=0.17'),
                      Line2D([0],[0],color=COL['grey'],lw=1.2,ls='--',label='Threshold: 70 nm'),
                      Line2D([0],[0],color='#111111',lw=1.2,ls=':',label='Mean: 100 nm')],
             frameon=False,fontsize=9.2,loc='upper right',ncol=1,columnspacing=.8,handlelength=1.3,handletextpad=.35)
    # D: exact half-open intervals; no activity at t=120
    d.set_xlim(0,120);d.set_ylim(-.5,1.7);d.set_yticks([1,0],['Trajectory A','Trajectory B']);d.set_xlabel('Time (s)')
    d.set_xticks([0,30,60,90,120]);d.set_axisbelow(True);d.grid(axis='x',color=COL['grid'],lw=.55)
    A=[(5,15),(45,55),(85,95)];B=[(0,5),(18,23),(36,41),(54,59),(72,77),(90,95)]
    for y,ints,col in [(1,A,COL['prom']),(0,B,COL['rna'])]:
        for start,end in ints:d.plot([start,end],[y,y],lw=9,color=col,solid_capstyle='butt')
    d.text(117,1,'3 × 10 s',ha='right',va='bottom',fontsize=8.2,color=COL['prom'])
    d.text(117,0,'6 × 5 s',ha='right',va='bottom',fontsize=8.2,color=COL['rna'])
    export(fig,'Figure_1_chromatin_encounters',MAIN)
    return {'gamma_broad_mean_nm':100,'gamma_narrow_mean_nm':100,'broad_P_lt70':float(gamma.cdf(70,a=2,scale=50)),'narrow_P_lt70':float(gamma.cdf(70,a=10,scale=10)),'A_encounters':len(A),'A_seconds':sum(e-s for s,e in A),'B_encounters':len(B),'B_seconds':sum(e-s for s,e in B)}

def draw_fiber(ax, coords, lw=3.3):
    verts=[coords[0]]
    codes=[MplPath.MOVETO]
    for i in range(1,len(coords)):
        prev=coords[i-1];cur=coords[i]
        verts.extend([(prev[0]+(cur[0]-prev[0])*.33,prev[1]+(cur[1]-prev[1])*.08),(prev[0]+(cur[0]-prev[0])*.66,prev[1]+(cur[1]-prev[1])*.92),cur]);codes.extend([MplPath.CURVE4]*3)
    ax.add_patch(PathPatch(MplPath(verts,codes),fill=False,lw=lw,edgecolor=COL['chrom'],capstyle='round',zorder=1))

def protein(ax,x,y,color,label,rad=.055):
    ax.add_patch(Circle((x,y),rad,facecolor=color,edgecolor='white',lw=.8,zorder=4));ax.text(x,y,label,ha='center',va='center',fontsize=7.5,color='white',fontweight='bold',zorder=5)

def f2():
    fig=plt.figure(figsize=(6.3,5.15));gs=fig.add_gridspec(2,3,left=.07,right=.98,top=.96,bottom=.07,height_ratios=[1,1.35],wspace=.18,hspace=.28)
    axs=[fig.add_subplot(gs[0,i]) for i in range(3)]
    lower=gs[1,:].subgridspec(1,2,width_ratios=[1.35,5.65],wspace=.025)
    la=fig.add_subplot(lower[0,0]);d=fig.add_subplot(lower[0,1])
    la.set_xlim(0,1);la.set_ylim(0,5);la.axis('off')
    for ax,L in zip(axs,'ABC'):panel(ax,L)
    # A direct proximity: single folded fibre
    a=axs[0];a.set(xlim=(0,1),ylim=(0,1));a.axis('off');a.text(.5,.90,'Direct proximity',ha='center',fontsize=9.2,fontweight='bold')
    coords=[(.07,.30),(.20,.35),(.33,.62),(.50,.68),(.66,.60),(.79,.34),(.93,.30)];draw_fiber(a,coords)
    a.add_patch(Rectangle((.27,.56),.11,.12,fc=COL['enh'],ec='white',lw=.8,zorder=3));a.add_patch(Rectangle((.63,.53),.11,.12,fc=COL['prom'],ec='white',lw=.8,zorder=3))
    a.text(.325,.74,'Enhancer',ha='center',color=COL['enh'],fontsize=7.6);a.text(.685,.72,'Promoter',ha='center',color=COL['prom'],fontsize=7.6)
    protein(a,.29,.48,COL['tf'],'TF');protein(a,.36,.50,COL['tf'],'TF');protein(a,.68,.43,COL['pol'],'Pol II',.092)
    a.plot([.69,.69],[.46,.22],color=COL['rna'],lw=2.2,zorder=4);a.text(.73,.15,'nascent RNA',fontsize=7,color=COL['rna'],va='center')
    # B shared local regulatory assembly (not membrane-bound)
    b=axs[1];b.set(xlim=(0,1),ylim=(0,1));b.axis('off');b.text(.5,.90,'Regulatory hub',ha='center',fontsize=9.2,fontweight='bold')
    draw_fiber(b,[(.06,.31),(.22,.34),(.36,.62),(.53,.66),(.68,.59),(.81,.35),(.95,.30)])
    b.add_patch(Ellipse((.53,.51),.63,.45,fc='#E69F0040',ec=COL['coact'],lw=1.4,ls='--',zorder=0))
    b.add_patch(Rectangle((.28,.56),.11,.12,fc=COL['enh'],ec='white',lw=.8,zorder=3));b.add_patch(Rectangle((.66,.53),.11,.12,fc=COL['prom'],ec='white',lw=.8,zorder=3))
    b.text(.335,.74,'Enhancer',ha='center',color=COL['enh'],fontsize=7.3);b.text(.715,.72,'Promoter',ha='center',color=COL['prom'],fontsize=7.3)
    protein(b,.36,.50,COL['tf'],'TF');protein(b,.52,.52,COL['coact'],'CoA',.067);protein(b,.70,.45,COL['pol'],'Pol II',.075)
    b.text(.53,.20,'Locally concentrated regulators',ha='center',fontsize=7.0,color=COL['grey'])
    # C temporal priming: same continuous fibre in each state, then spatial separation
    c=axs[2];c.set(xlim=(0,1),ylim=(0,1));c.axis('off');c.text(.5,.90,'Persistent promoter priming',ha='center',fontsize=9.0,fontweight='bold')
    # Two states of the same continuous chromatin system: a close encounter,
    # followed by spatial separation while competence is retained at P*.
    draw_fiber(c,[(.02,.31),(.13,.33),(.25,.58),(.38,.62),(.49,.56),(.57,.34),(.63,.31)],lw=2.4)
    c.add_patch(Rectangle((.18,.52),.08,.10,fc=COL['enh'],ec='white',lw=.7,zorder=3));c.add_patch(Rectangle((.40,.50),.08,.10,fc=COL['prom'],ec='white',lw=.7,zorder=3))
    c.text(.22,.68,'E',ha='center',color=COL['enh'],fontweight='bold',fontsize=8);c.text(.44,.65,'P',ha='center',color=COL['prom'],fontweight='bold',fontsize=8)
    c.text(.31,.20,'Encounter',ha='center',fontsize=7.0)
    c.add_patch(FancyArrowPatch((.64,.46),(.76,.46),arrowstyle='-|>',mutation_scale=10,color=COL['grey'],lw=1.1));c.text(.70,.52,'time',ha='center',fontsize=6.5)
    draw_fiber(c,[(.75,.31),(.78,.32),(.81,.54),(.85,.59),(.90,.55),(.94,.34),(.99,.31)],lw=2.4)
    c.add_patch(Rectangle((.78,.49),.045,.10,fc=COL['enh'],ec='white',lw=.6,zorder=3));c.add_patch(Rectangle((.93,.49),.045,.10,fc=COL['primed'],ec='white',lw=.6,zorder=3))
    c.text(.80,.65,'E',ha='center',color=COL['enh'],fontweight='bold',fontsize=7.3);c.text(.953,.65,'P*',ha='center',color=COL['primed'],fontweight='bold',fontsize=8)
    c.text(.89,.20,'Separated; primed',ha='center',fontsize=6.7,color=COL['primed'])
    # D five aligned illustrative signals on independent display scales
    d.set_xlim(0,100);d.set_ylim(0,5);d.set_yticks([]);d.set_xlabel('Illustrative time (arbitrary units)');d.set_xticks([0,20,40,60,80,100]);d.grid(axis='x',color=COL['grid'],lw=.55);d.set_axisbelow(True)
    x=np.linspace(0,100,1001); prox=((x>=20)&(x<=34)).astype(float); occ=.82*np.exp(-np.maximum(x-23,0)/16)*(x>=23); act=((x>=30)&(x<=56)).astype(float)
    init=np.zeros_like(x);init[[np.argmin(abs(x-q)) for q in [34,39,43,49,53,56]]]=.72
    # delayed causal reporter response, normalized only for display
    sig=np.zeros_like(x)
    for onset in [34,39,43,49,53,56]: sig += np.where(x>=onset+4,1.0*np.exp(-(x-(onset+4))/19),0)
    sig=sig/(sig.max() or 1)*.84
    tracks=[('Enhancer-promoter proximity',prox,COL['prom']),('Regulatory occupancy',occ,COL['tf']),('Promoter activity',act,COL['primed']),('Transcriptional initiation',init,COL['rna']),('Nascent RNA fluorescence',sig,COL['rna'])]
    panel(d,'D')
    for i,(label,y,col) in enumerate(tracks):
        y0=4.55-i*.88; d.plot(x,y0+y*.55,color=col,lw=1.8,zorder=2);la.text(.98,y0+.23,label,ha='right',va='center',fontsize=7.5,color=COL['text'])
        d.plot([0,100],[y0-.08,y0-.08],color=COL['grid'],lw=.55)
    d.text(.5,1.04,'Illustrative temporal relationships',transform=d.transAxes,ha='center',fontsize=9.5,fontweight='bold')
    export(fig,'Figure_2_regulatory_mechanisms',MAIN)

def f3():
    dat=pd.read_csv(ROOT/'results'/'Table_S2_temporal_retention.csv');fig,ax=plt.subplots(figsize=(7.65,3.5));
    aa=dat.dropna(subset=['Alexander_detectability_percent'])
    # Keep the Tünnermann 240 s row with its NaN so Matplotlib leaves the
    # unevaluated cadence visibly disconnected rather than bridging it.
    tt=dat[['interval_seconds','Tunnermann_detectability_percent']].sort_values('interval_seconds')
    ax.plot(aa.interval_seconds,aa.Alexander_detectability_percent,'o-',lw=1.8,ms=4.5,color=COL['prom'],label='Alexander: 95 reconstructed candidate intervals')
    ax.plot(tt.interval_seconds,tt.Tunnermann_detectability_percent,'s--',lw=1.8,ms=4.5,color=COL['rna'],label='Tünnermann: 3,154 reconstructed reference intervals')
    ax.set(xlabel='Sampling interval (s)',ylabel='Reference-interval detectability (%)',xlim=(20,315),ylim=(0,105));ax.set_xticks(sorted(dat.interval_seconds.unique()));ax.set_yticks(np.arange(0,101,20));ax.grid(axis='y',color=COL['grid'],lw=.6);ax.legend(frameon=False,loc='lower left',fontsize=7.6)
    # endpoint values occupy whitespace to right, beyond the last sampled x location
    ax.text(1.01,.365,'36.4%',transform=ax.transAxes,color=COL['prom'],fontweight='bold',fontsize=9,va='center')
    ax.text(1.01,.285,'32.2%',transform=ax.transAxes,color=COL['rna'],fontweight='bold',fontsize=9,va='center')
    fig.subplots_adjust(left=.12,right=.87,bottom=.18,top=.94)
    export(fig,'Figure_3_temporal_detectability',MAIN)

def f4():
    fig,ax=plt.subplots(figsize=(7.0,3.55));ax.set(xlim=(0,1.03),ylim=(0,1));ax.axis('off')
    fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98)
    # Three restrained bands group the five ordered mathematical stages.
    groups=[(.02,.22,.21,.66,'Biological generation','#EDF3F6'),(.24,.22,.59,.66,'Experimental observation','#F4F6F8'),(.84,.22,.15,.66,'Mechanistic inference','#F2F0F7')]
    for x,y,w,h,label,color in groups:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.018',fc=color,ec='#C6CFD6',lw=.9,zorder=0))
        ax.text(x+w/2,y+h-.06,label,ha='center',va='center',fontsize=8.3,fontweight='bold')
    # Consistent box widths, generous labels and short arrow spans keep the
    # mathematical sequence legible at final publication size.
    boxes=[(.035,.49,.18,.20,'Generating\nmechanism\n(m, θ)',COL['enh']),(.25,.49,.18,.20,'Latent biological\nprocesses\nX(t)',COL['chrom']),(.465,.49,.17,.20,'Observation\noperator\nO$_{\\phi}$',COL['cohesin']),(.67,.49,.145,.20,'Observed\nmeasurements\nY',COL['prom']),(.85,.49,.14,.20,'Summary statistics\nand inference\nS(Y), f',COL['primed'])]
    for x,y,w,h,lab,col in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012,rounding_size=.02',fc='white',ec=col,lw=1.6,zorder=2))
        ax.text(x+w/2,y+h/2,lab,ha='center',va='center',fontsize=7.6,zorder=3,linespacing=1.18)
    for (x1,x2) in [(.222,.243),(.438,.460),(.643,.665),(.823,.845)]:
        ax.add_patch(FancyArrowPatch((x1,.59),(x2,.59),arrowstyle='-|>',mutation_scale=8,lw=1.25,color=COL['grey'],zorder=4))
    # Observation settings point only to the observation operator.
    ax.add_patch(FancyArrowPatch((.55,.46),(.55,.355),arrowstyle='-|>',mutation_scale=8,lw=1.0,color=COL['cohesin']))
    ax.text(.55,.295,'Sampling interval and phase · coordinate uncertainty\nMissing observations · reporter response · observation duration\nAvailable measurement modalities',ha='center',va='center',fontsize=7.5,color=COL['text'],linespacing=1.05)
    ax.text(.50,.12,'Distinct mechanisms can yield overlapping observable predictions.',ha='center',va='center',fontsize=7.8,color=COL['grey'])
    export(fig,'Figure_4_epmap_framework',MAIN)

def f5():
    d=pd.read_csv(ROOT/'results'/'synthetic_benchmark'/'expanded'/'expanded_pairwise_metrics.csv')
    wanted=['M1_vs_M3','M2a_vs_M2b','M2b_vs_M3']
    d=d[(d.condition_id.eq('COND001'))&d.comparison.isin(wanted)].copy()
    if set(d.comparison)!=set(wanted) or len(d)!=3:raise ValueError('Expected the three registered COND001 pairwise comparisons')
    d['comparison']=pd.Categorical(d.comparison,categories=wanted,ordered=True);d=d.sort_values('comparison').reset_index(drop=True)
    d['balanced_accuracy_percent']=100*d.balanced_accuracy
    d['configuration_hierarchical_95_ci_low_percent']=100*d.hierarchical_ci_low
    d['configuration_hierarchical_95_ci_high_percent']=100*d.hierarchical_ci_high
    labels=['M1 vs M3\nDirect proximity vs\npersistent priming','M2a vs M2b\nIndependent hub vs\nproximity-dependent hub','M2b vs M3\nProximity-dependent hub vs\npersistent priming']
    fig=plt.figure(figsize=(7.15,3.5));gs=fig.add_gridspec(1,3,left=.07,right=.985,top=.90,bottom=.19,wspace=.045,width_ratios=[1.45,1.35,1.15]);labax=fig.add_subplot(gs[0,0]);ax=fig.add_subplot(gs[0,1]);numax=fig.add_subplot(gs[0,2],sharey=ax)
    y=np.arange(3)[::-1];est=d.balanced_accuracy_percent.to_numpy();lo=d.configuration_hierarchical_95_ci_low_percent.to_numpy();hi=d.configuration_hierarchical_95_ci_high_percent.to_numpy()
    labax.set_xlim(0,1);labax.set_ylim(-.6,2.6);labax.axis('off');labax.text(.02,2.52,'Mechanism comparison',fontsize=8.1,fontweight='bold',va='top')
    for yy,l in zip(y,labels):labax.text(.02,yy,l,ha='left',va='center',fontsize=7.5,linespacing=1.2)
    ax.errorbar(est,y,xerr=[est-lo,hi-est],fmt='o',color=COL['navy'],ecolor=COL['navy'],capsize=3,lw=1.4,ms=5,zorder=3)
    ax.axvline(50,color=COL['grey'],ls='--',lw=1.1);ax.set(xlim=(35,100),ylim=(-.6,2.6),xlabel='Balanced accuracy (%)');ax.set_yticks(y,['']*3);ax.grid(axis='x',color=COL['grid'],lw=.55);ax.set_axisbelow(True)
    numax.set_xlim(0,1);numax.set_ylim(-.6,2.6);numax.axis('off');numax.text(.02,2.52,'Balanced accuracy (%)\n[Hierarchical 95% interval]',fontsize=8.0,fontweight='bold',va='top')
    for yy,m,l0,h0 in zip(y,est,lo,hi):numax.text(.02,yy,f'{m:.2f} [{l0:.2f}, {h0:.2f}]',ha='left',va='center',fontsize=7.6)
    export(fig,'Figure_5_pairwise_recovery',MAIN)

def s1():
    d=pd.read_csv(ROOT/'results'/'empirical'/'coordinate_noise_sensitivity.csv')
    names={'Yang_340kb_control_5s':'Yang 340 kb control, 5 s','Yang_170kb_control_5s':'Yang 170 kb control, 5 s','Sabate_Adjacent_highfreq_9s':'Sabaté adjacent, 9 s'}
    styles={'Yang_340kb_control_5s':('o','-'),'Yang_170kb_control_5s':('s','--'),'Sabate_Adjacent_highfreq_9s':('^','-.')}
    fig,axs=plt.subplots(1,2,figsize=(7.15,3.45));
    for ax,L in zip(axs,'AB'):panel(ax,L)
    for key,label in names.items():
        g=d[d.dataset.eq(key)].sort_values('noise_sd_per_relative_axis_nm');marker,ls=styles[key]
        axs[0].errorbar(g.noise_sd_per_relative_axis_nm,g.rmse_nm_mc_mean,yerr=g.rmse_nm_mc_se,marker=marker,ls=ls,ms=4,lw=1.3,capsize=2,color={'Yang_340kb_control_5s':COL['prom'],'Yang_170kb_control_5s':COL['teal'],'Sabate_Adjacent_highfreq_9s':COL['rna']}[key],label=label)
        axs[1].errorbar(g.noise_sd_per_relative_axis_nm,100*g.threshold_100nm_discordance_mc_mean,yerr=100*g.threshold_100nm_discordance_mc_se,marker=marker,ls=ls,ms=4,lw=1.3,capsize=2,color={'Yang_340kb_control_5s':COL['prom'],'Yang_170kb_control_5s':COL['teal'],'Sabate_Adjacent_highfreq_9s':COL['rna']}[key],label=label)
    axs[0].set(xlabel='Added relative-coordinate noise (nm per axis, SD)',ylabel='Distance RMSE (nm)');axs[1].set(xlabel='Added relative-coordinate noise (nm per axis, SD)',ylabel='Discordance at 100 nm threshold (%)')
    axs[0].set_xlim(0,200);axs[0].set_xticks([0,50,100,150,200]);axs[0].set_ylim(0,260);axs[0].set_yticks([0,50,100,150,200,250])
    axs[1].set_xlim(0,200);axs[1].set_xticks([0,50,100,150,200]);axs[1].set_ylim(0,18);axs[1].set_yticks([0,5,10,15])
    for ax in axs:ax.grid(axis='y',color=COL['grid'],lw=.5)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.01),fontsize=7.5)
    fig.subplots_adjust(left=.11,right=.98,bottom=.28,top=.93,wspace=.28)
    export(fig,'Figure_S1_coordinate_uncertainty',SUP)

def s2():
    d=pd.read_csv(ROOT/'results'/'empirical'/'additional_missingness_sensitivity.csv')
    datasets=[('Yang_340kb_control_5s','Yang 340 kb control\n5 s'),('Sabate_Adjacent_highfreq_9s','Sabaté adjacent\nhigh-frequency, 9 s'),('Sabate_Adjacent_standard_30s','Sabaté adjacent\nstandard, 30 s')]
    order=['uniform','window_end_biased','distance_high_removed','distance_low_removed']
    display=['Uniform','Temporal\nweighting','Preferential removal\nof larger distances','Preferential removal\nof smaller distances']
    colors=[COL['navy'],COL['cohesin'],COL['rna'],COL['teal']]
    fig,axs=plt.subplots(1,3,figsize=(7.75,4.05),sharey=True);fig.subplots_adjust(left=.29,right=.99,bottom=.15,top=.76,wspace=.12)
    for j,((key,title),ax) in enumerate(zip(datasets,axs)):
        g=d[(d.dataset.eq(key))&(d.target_additional_removal_fraction.eq(.4))&(d.metric.eq('mean_track_distance_shift_nm'))]
        # The source table contains the source-verified 100-realisation summaries.
        vals=[]
        for p in order:
            r=g[g.pattern.eq(p)]
            if len(r)!=1:raise ValueError(f'Expected one row for {key}/{p}; found {len(r)}')
            vals.append(r.iloc[0])
        yy=np.arange(4)[::-1]
        for k,(r,y0) in enumerate(zip(vals,yy)):
            ax.errorbar(r['mean'],y0,xerr=[[r['mean']-r['track_bootstrap_ci_low']],[r['track_bootstrap_ci_high']-r['mean']]],fmt='o',color=colors[k],ecolor=colors[k],capsize=2.5,lw=1.2,ms=4)
        ax.axvline(0,color=COL['grey'],ls='--',lw=1);ax.set_title(title,pad=15,linespacing=1.05);ax.text(.5,1.25,'ABC'[j],transform=ax.transAxes,ha='center',va='bottom',fontsize=11.5,fontweight='bold',clip_on=False);ax.set_xlim(-85,55);ax.set_xticks([-80,-40,0,40]);ax.grid(axis='x',color=COL['grid'],lw=.5);ax.set_axisbelow(True)
        if j==0:ax.set_yticks(yy,display,fontsize=7.5);ax.set_ylabel('Additional spatial-observation removal scheme')
        else:ax.tick_params(labelleft=False)
    fig.supxlabel('Change in mean spatial separation (nm)',y=.055,fontsize=8.7)
    export(fig,'Figure_S2_missingness_sensitivity',SUP)

def s3():
    d=pd.read_csv(ROOT/'results'/'Table_S7_modality_contrasts.csv')
    order=['Joint vs spatial only','Joint vs transcription only (post hoc)','Joint vs transcription without direct activity features','Joint-temporal vs joint']
    labels=['Joint vs spatial only','Joint vs transcription only\n(post hoc)','Joint vs transcription without\ndirect activity features','Joint-temporal vs joint']
    d['ord']=d.feature_comparison.map({x:i for i,x in enumerate(order)});d=d.sort_values('ord')
    fig=plt.figure(figsize=(7.15,3.7));gs=fig.add_gridspec(1,3,left=.07,right=.985,top=.90,bottom=.19,wspace=.02,width_ratios=[1.35,1.3,.93]);la=fig.add_subplot(gs[0,0]);ax=fig.add_subplot(gs[0,1]);na=fig.add_subplot(gs[0,2],sharey=ax)
    y=np.arange(4)[::-1];mid=d.balanced_accuracy_difference_percentage_points.to_numpy();lo=d.configuration_hierarchical_95_ci_low_pp.to_numpy();hi=d.configuration_hierarchical_95_ci_high_pp.to_numpy()
    la.set_xlim(0,1);la.set_ylim(-.55,3.55);la.axis('off');la.text(.02,3.48,'Feature comparison',fontsize=8.1,fontweight='bold',va='top')
    for yy,ll in zip(y,labels):la.text(.02,yy,ll,ha='left',va='center',fontsize=7.5,linespacing=1.2)
    ax.errorbar(mid,y,xerr=[mid-lo,hi-mid],fmt='o',color=COL['teal'],ecolor=COL['teal'],capsize=2.5,lw=1.2,ms=4)
    ax.axvline(0,color=COL['grey'],ls='--',lw=1);ax.set(xlim=(-5,60),ylim=(-.55,3.55),xlabel='Change in balanced accuracy (percentage points)');ax.set_yticks(y,['']*4);ax.grid(axis='x',color=COL['grid'],lw=.5);ax.set_axisbelow(True)
    na.set_xlim(0,1);na.set_ylim(-.55,4.25);na.axis('off');na.text(.02,4.05,'Change (points)\n[Hierarchical 95% interval]',fontsize=7.8,fontweight='bold',va='top')
    for yy,m,l0,h0 in zip(y,mid,lo,hi):na.text(.02,yy,f'{m:.2f} [{l0:.2f}, {h0:.2f}]',ha='left',va='center',fontsize=7.5)
    export(fig,'Figure_S3_modality_ablation',SUP)

def s4():
    d=pd.read_csv(ROOT/'results'/'Table_S8_applicability.csv');sp=d[d.observable.eq('Mean distance (nm)')].reset_index(drop=True);ac=d[~d.observable.eq('Mean distance (nm)')].reset_index(drop=True)
    rename={'Yang 340 kb control, 5 s':'Yang 340 kb control, 5 s','Yang 340 kb RAD21 depletion, 5 s':'Yang 340 kb RAD21 depletion, 5 s','Yang 340 kb enhancer deletion, 5 s':'Yang 340 kb enhancer deletion, 5 s','Yang 170 kb control, 5 s':'Yang 170 kb control, 5 s','Yang 170 kb control, 0.5 s':'Yang 170 kb control, 0.5 s','Sabaté adjacent, high-frequency, 9 s':'Sabaté adjacent, high-frequency, 9 s','Sabaté adjacent, standard, 30 s':'Sabaté adjacent, standard, 30 s'}
    labs=[rename.get(x,x).replace(', high-frequency, ', ', high-frequency,\n').replace(', standard, ', ', standard,\n').replace(', control, ', ', control,\n').replace(', depletion, ', ', depletion,\n').replace(', deletion, ', ', deletion,\n') for x in sp.dataset_condition]
    fig=plt.figure(figsize=(6.1,5.1));gs=fig.add_gridspec(2,1,left=.22,right=.96,top=.87,bottom=.12,hspace=.38,height_ratios=[7,2]);ax=fig.add_subplot(gs[0,0]);bx=fig.add_subplot(gs[1,0])
    y=np.arange(len(sp))[::-1]
    ax.hlines(y,sp.synthetic_q05,sp.synthetic_q95,color='#C6D9E8',lw=5,zorder=1,label='Synthetic 5th–95th percentile')
    ax.plot(sp.synthetic_median,y,'|',color=COL['grey'],ms=10,mew=2,label='Synthetic median',zorder=3)
    ax.scatter(sp.empirical_value,y,marker='o',s=28,color=COL['rna'],label='Empirical value',zorder=4)
    ax.set_yticks(y,labs,fontsize=7.5);ax.set_xlabel('Mean distance (nm)');ax.set_ylim(-.7,len(sp)-.3);ax.set_xlim(170,490);ax.set_xticks([200,250,300,350,400,450]);ax.grid(axis='x',color=COL['grid'],lw=.5);ax.set_axisbelow(True);panel(ax,'A')
    bx.set_xlim(0,1.03);bx.set_xticks([0,.2,.4,.6,.8,1.0]);by=np.arange(len(ac))[::-1];bx.hlines(by,ac.synthetic_q05,ac.synthetic_q95,color='#C6D9E8',lw=5,zorder=1)
    bx.plot(ac.synthetic_median,by,'|',color=COL['grey'],ms=10,mew=2);bx.scatter(ac.empirical_value,by,marker='o',s=28,color=COL['rna'],zorder=4)
    bx.set_yticks(by,['Positive-frame fraction','Active-track fraction'],fontsize=7.5);bx.set_xlim(0,1.03);bx.set_ylim(-.55,1.55);bx.set_xlabel('Fraction');bx.grid(axis='x',color=COL['grid'],lw=.5);bx.set_axisbelow(True);panel(bx,'B')
    handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.60,.99),fontsize=7.5)
    export(fig,'Figure_S4_empirical_synthetic_ranges',SUP)

def main():
    qc=f1();f2();f3();f4();f5();s1();s2();s3();s4()
    (OUT/'validation').mkdir(parents=True,exist_ok=True)
    pd.DataFrame(layout_rows).to_csv(OUT/'validation'/'text_bbox_audit.csv',index=False)
    return qc

if __name__=='__main__':print(main())
