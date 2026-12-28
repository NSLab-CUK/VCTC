"""Regenerate English LaTeX tables from completed result panels only.

This can run while experiments are active. Incomplete panels contribute only
completion counts, never partially evaluated accuracy to a main-result table.
It does not mark an experiment complete, start inference, or alter its data.
"""
from __future__ import annotations
import argparse,csv,json,math,os,hashlib
import shutil
from datetime import datetime,timezone
from pathlib import Path
import run_experiments as pilot
import numpy as np

ROOT=Path(__file__).resolve().parent
PAPER=ROOT.parent/'paper'
DISPLAY={'college':'CollegeMsg','collegemsg':'CollegeMsg','email':'email-Eu-core','mathoverflow':'MathOverflow'}
SEEDS={11,22,33,44,55}
CPU_MODELS={'A0','A1','A2','A3','A4','A5','A6','A6_tree','A7_poisson',
 'CN','RA','AA','PA','LocalPath','Katz','TemporalCN','TemporalRA','TemporalKatz',
 'Frequency','Recency','Memory','EdgeBank','EdgeBankWindow','Base3Frozen','BPProbability','BPPMI','TKDE_TriadApprox'}

def valid_cpu_window(rows,window,negatives,sidecar):
    """Require every reported model/seed/risk, the cutoff and common universe."""
    models={r['model'] for r in rows};expected={(s,r) for s in SEEDS for r in ('overall','first','repeat')}
    if not CPU_MODELS.issubset(models):return False,'missing prescribed model'
    if set(sidecar.get('completed_seeds',[]))!=SEEDS:return False,'incomplete sidecar seed set'
    baseline={(int(r['seed']),r['state']):r for r in rows if r['model']=='A0'}
    if set(baseline)!=expected:return False,'incomplete A0 seed/risk keys'
    protocol='sampled' if negatives else 'full'
    for model in models:
        selected=[r for r in rows if r['model']==model]
        if len(selected)!=len(expected) or {(int(r['seed']),r['state']) for r in selected}!=expected:
            return False,'incomplete or duplicate model/seed/risk keys'
        for r in selected:
            if int(r['window'])!=window['index'] or abs(float(r['T'])-window['T'])>1e-10:
                return False,'window identity or cutoff mismatch'
            if int(r['negatives'])!=negatives or r['protocol']!=protocol:return False,'candidate protocol mismatch'
            reference=baseline[int(r['seed']),r['state']]
            for key in ('candidates','positives'):
                if int(r[key])!=int(reference[key]):return False,'candidate or label counts differ across methods'
    version=sidecar.get('topKpolicy_version',sidecar.get('base3_policy_version',0))
    if int(version)<2:return False,'Base3 known-node top-k correction pending'
    return True,'all reported model/seed/risk keys and protocol fields agree'

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    for r in rows:
        for k,v in r.items():
            try:r[k]=float(v)
            except (ValueError,TypeError):pass
    return rows
def tex(value):
    return str(value).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
def number(value,digits=4):
    try:return f'{float(value):.{digits}f}' if math.isfinite(float(value)) else '--'
    except (ValueError,TypeError):return '--'

def precise_number(value):
    """Math-mode number retaining small nonzero AP values and contrasts."""
    try:
        value=float(value)
        if math.isfinite(value) and 0<abs(value)<1e-4:
            exponent=math.floor(math.log10(abs(value)))
            return rf'{value/10**exponent:.2f}\times10^{{{exponent}}}'
    except (ValueError,TypeError):pass
    return number(value)

def ap_cell(mean,sd):
    mean=float(mean);sd=float(sd)
    if not math.isfinite(mean):return '--'
    if sd<1e-14:return '$'+precise_number(mean)+'$'
    if 0<abs(mean)<1e-4:
        exponent=math.floor(math.log10(abs(mean)));scale=10**exponent
        return rf'$({mean/scale:.2f}\pm{sd/scale:.2f})\times10^{{{exponent}}}$'
    return '$'+number(mean)+r'\pm'+precise_number(sd)+'$'
def write(path,content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(content,encoding='utf-8');os.replace(temp,path)
def table(caption,label,columns,rows,alignment=None):
    alignment=alignment or 'l'+'r'*(len(columns)-1)
    lines=[r'\begin{table}[htbp]',r'\caption{'+caption+r'}\label{'+label+'}',r'\centering\small',
           r'\begin{tabular}{'+alignment+'}',r'\toprule',' & '.join(columns)+r' \\',r'\midrule']
    lines+=[' & '.join(map(str,row))+r' \\' for row in rows]
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}',r'\end{table}',''])

def applicability(dest):
    base=ROOT/'applicability_results'
    if not (base/'manifest.json').exists():write(dest/'applicability_results.tex','The applicability suite has not completed.\n');return
    summary=csv_rows(base/'summary.csv');intervals=csv_rows(base/'paired_bootstrap.csv');audits=csv_rows(base/'window_audit.csv')
    lookup={(r['scenario'],r['state'],r['model']):r for r in summary}
    scenarios=['closure_control','reply_dominated','exogenous_topics','coarse_timestamps','short_history']
    names=['Closure control','Reply dominated','Exogenous topics','Coarse timestamps','Short history']
    rows=[]
    for scenario,name in zip(scenarios,names):
        rows.append([name]+[number(lookup[scenario,'first',m]['AP_mean']) for m in ['A0','A1','A4','A6_tree']])
    text=table('First-link AP in the completed applicability suite. Each entry averages the defined AP values on an 18-window test calendar within each of five independently generated sequences, then gives equal weight to the five seeds. The closure control repeats the earlier pilot.',
               'tab:applicability',['Setting','A0','A1','A4','A6--Tree'],rows)
    text+='Rounding timestamps reduces first-link AP from 0.1541 to 0.1180 for A4 in this paired mechanism design. In the short-history setting, A1 and A4 have indistinguishable AP at the displayed precision; their added closure features cannot compensate for the loss of usable history. The exogenous-topic and reply-dominated results likewise do not establish a universal benefit from exact variance normalization. These outcomes are limitations of the tested predictors under the stated generators.\n'
    rows=[]
    for scenario,name in zip(scenarios,names):
        candidates=[r for r in intervals if r['scenario']==scenario and r['state']=='first' and r['model']=='A4' and r['reference']=='A1']
        if candidates:
            r=candidates[0];rows.append([name,number(r['mean_AP_difference']),f"[{number(r['lower95'])}, {number(r['upper95'])}]"])
    text+=table('Paired first-link AP differences, A4 minus A1, in the applicability suite. Percentile intervals use 1000 paired sequence-and-time-block resamples; comparisons are exploratory.','tab:applicability-ci',['Setting','Difference',r'95\% interval'],rows)
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib_cache'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(6.4,6.0),layout='constrained')
    x=np.arange(5)
    for offset,(m,color,label) in enumerate([('A0','#7b8794','A0: base'),('A1','#2274a5','A1: raw closure'),('A4','#b45036','A4: VCTC'),('A6_tree','#668a40','A6: tree')]):
        vals=[lookup[s,'first',m]['AP_mean'] for s in scenarios]
        axes[0].bar(x+(offset-1.5)*.18,vals,width=.18,color=color,label=label)
    axes[0].set_ylabel('First-link average precision');axes[0].set_title('(a) Full-candidate prediction',loc='left',fontsize=10)
    axes[0].set_xticks(x,names,rotation=15,ha='right');axes[0].legend(ncol=2,fontsize=8,frameon=False)
    coverage=[]
    for s in scenarios:
        valid=[r['two_hop_positive_coverage'] for r in audits if r['scenario']==s and r['part']=='test' and math.isfinite(r['two_hop_positive_coverage'])]
        coverage.append(np.mean(valid) if valid else 0)
    axes[1].bar(x,coverage,color='#596e84',width=.6)
    axes[1].set_ylabel('Two-hop positive coverage');axes[1].set_title('(b) Structural coverage, all positive states',loc='left',fontsize=10)
    axes[1].set_xticks(x,names,rotation=15,ha='right');axes[1].set_ylim(0,1)
    for ax in axes:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(PAPER/'figures'/'applicability.pdf');fig.savefig(PAPER/'figures'/'applicability.png',dpi=600);plt.close(fig)
    text+=r'\begin{figure}[htbp]\centering\includegraphics[width=0.95\linewidth]{figures/applicability.pdf}\caption{Completed controlled applicability experiments. AP uses the first-link risk set; coverage is the fraction of all known-node positive pairs with two-hop structural support, averaged over test windows and seeds. The coverage population therefore differs from the first-link AP population.}\label{fig:applicability}\end{figure}'+'\n'
    write(dest/'applicability_results.tex',text)

def data_results(dest):
    path=ROOT/'data_audit'/'dataset_splits.csv'
    if not path.exists():write(dest/'data_results.tex','Data descriptives have not been generated.\n');return
    rows=csv_rows(path);manifest=load(ROOT/'data_audit'/'manifest.json');output=[]
    for name in DISPLAY:
        if name not in manifest['datasets']:continue
        m=manifest['datasets'][name];split={r['split']:r for r in rows if r['dataset']==name}
        output.append([DISPLAY[name],f"{int(m['retained_nodes']):,}",f"{int(m['retained_events']):,}",
                       f"{int(m['self_loops_removed']):,}"])
    text=table('Actual cleaned data counts. Duplicate endpoint--timestamp records are retained; self-loops are removed. Nodes are distinct endpoints of retained non-self events.','tab:observed-data',['Dataset','Nodes','Events','Self-loops removed'],output)
    output=[]
    for name in ('college','email','mathoverflow'):
        split={r['split']:r for r in rows if r['dataset']==name}
        output.append([DISPLAY[name]]+[f"{int(split[s]['events']):,}" for s in ('train','validation','test')]+[number(split['train']['same_timestamp_event_fraction'],3)])
    text+=table('Observed event counts under the calendar 60:20:20 split. The final column is the fraction of training events that share their timestamp with another event. Only complete label windows contribute to prediction metrics.','tab:observed-splits',['Dataset','Train','Validation','Test','Tie fraction'],output)
    calendar=ROOT/'data_audit'/'calendar_windows.csv'
    if calendar.exists():
        cal=csv_rows(calendar);output=[]
        for name in ('college','email','mathoverflow'):
            selected=[r for r in cal if r['dataset']==name and r['split']=='test']
            output.append([DISPLAY[name],len(selected)]+[sum(r[key]>0 for r in selected) for key in
                ('known_positive_pairs','first_positive_pairs','repeat_positive_pairs')])
        text+=table('Test calendar windows and windows with defined AP. A risk set requires at least one positive for AP. Zero-positive windows remain in the bootstrap calendar.','tab:eligible-windows',['Dataset','Calendar','Combined AP','First AP','Repeat AP'],output)
        gaps=csv_rows(ROOT/'data_audit'/'largest_event_gaps.csv')
        gap=max(r['gap_days'] for r in gaps if r['dataset']=='email')
        text+=f'The email stream contains an observed inter-event gap of {gap:.2f} days. Only six of its 160 test windows contain known-node positives, and only five contain first-link positives. Its AP and time-block intervals consequently summarize very sparse test evidence; the calendar-window count must not be interpreted as the number of informative AP observations.\n'
    write(dest/'data_results.tex',text)

def real_results(dest):
    status={};text='';combined_available=(ROOT/'combined_results'/'completion.json').exists()
    for name in ('college','email','mathoverflow'):
        base=ROOT/'real_results'/name;planpath=base/'plan.json'
        if not planpath.exists():status[name]={'complete':False,'windows_done':0};continue
        plan=load(planpath);expected={int(w['index']) for w in plan if w['split']=='test'}
        window_by_id={int(w['index']):w for w in plan}
        protocols=[100,20,500] if name=='mathoverflow' else [0]
        status[name]={}
        for neg in protocols:
            rows=[];completed=[];raw_finished=0;reasons=[]
            for index in sorted(expected):
                path=base/'test'/f'window{index:04d}_neg{neg}.csv'
                if not path.exists() or not path.with_suffix('.json').exists():continue
                content=csv_rows(path)
                sidecar=load(path.with_suffix('.json'))
                if {int(r['seed']) for r in content}==SEEDS:raw_finished+=1
                valid,reason=valid_cpu_window(content,window_by_id[index],neg,sidecar)
                if not valid:reasons.append(reason);continue
                completed.append(index);rows.extend(content)
            complete=set(completed)==expected and bool(expected)
            status[name][str(neg)]={'complete':complete,'windows_done':raw_finished,'windows_verified':len(completed),
                                   'windows_required':len(expected),'pending_audits':sorted(set(reasons))}
            if not complete or combined_available:continue
            summaries=pilot.summarize(rows);lookup={(r['model'],r['state']):r for r in summaries};models=sorted({r['model'] for r in summaries})
            output=[]
            for model in models:
                cells=[]
                for risk in ('overall','first','repeat'):
                    r=lookup.get((model,risk),{})
                    cells.append('$'+number(r.get('AP_mean'))+r'\pm'+number(r.get('AP_seed_sd'))+'$' if r else '--')
                output.append([tex(model)]+cells)
            scope='full known-node candidates' if neg==0 else f'{neg} sampled negatives per source, state and window'
            text+=table(f'Completed {DISPLAY[name]} panel: {scope}. AP entries are means and sample standard deviations of five seed-level time-window averages. Deterministic full-candidate baselines have zero between-seed variation. Sampled AP uses inverse-inclusion weights.',
                        f'tab:real-{name}-{neg}',['Method','Combined AP','First-link AP','Repeat AP'],output)
    pending=[]
    for name,s in status.items():
        for neg,p in s.items():
            if isinstance(p,dict) and not p['complete']:
                label='full' if neg=='0' else 'negative budget '+neg
                pending.append(f"{DISPLAY[name]} ({label}): {p['windows_done']}/{p['windows_required']} windows")
    if pending:text+='At this artifact refresh, the following main panels are incomplete: '+tex('; '.join(pending))+'. Their partial accuracy estimates are excluded from the main-result tables.\n'
    deep=ROOT/'deep_baselines'/'completed_summary.csv'
    if combined_available:
        text+=r'\input{generated/combined_results}'+'\n'
    elif deep.exists():
        rows=csv_rows(deep)
        if rows:
            output=[[tex(r.get('dataset',r.get('scenario'))),tex(r['model']),tex(r['state']),number(r.get('AP_mean'))] for r in rows]
            text+=table('Completed author-encoder panels admitted by the deep-suite completion audit.','tab:deep-completed',['Dataset','Model','Risk set','AP'],output)
    else:text+='No complete five-seed author-encoder panel has yet been admitted by the deep-suite completion audit. Running checkpoints and model-throughput measurements are not prediction results.\n'
    write(dest/'real_results.tex',text or 'No complete real-network panel is available.\n')
    return status

def mechanism_results(dest):
    path=ROOT/'mechanism_results'/'manifest.json'
    if path.exists() and load(path).get('completed'):
        manifest=load(path);base=path.parent;summary=csv_rows(base/'summary.csv');paired=csv_rows(base/'paired_sensitivity.csv')
        text=f"The auxiliary suite completed all {manifest['observed_final_configurations']} configured dataset--variant--seed configurations and {manifest['observed_scaling_workers']} independent scaling workers. Each prediction configuration selects at most eight training, three validation and four test cutoffs spread across the corresponding calendar intervals. It retains every known-node positive and up to 2000 globally uniform negatives per risk state, with inverse-inclusion weights. The default structural window is $7H$, with common $30H$ warm-up for comparable configurations. The separate seven-day-horizon CollegeMsg panel uses $7H=49$ days of warm-up because $30H$ exceeds its training interval; the three-day-horizon panel retains $30H=90$ days. These small sampled panels can yield high-variance weighted AP; their estimates are not directly comparable with the full-candidate main results or the per-source MathOverflow sampling protocol.\n"
        lookup={(r['dataset'],r['variant'],r['model'],r['stratum']):r for r in summary}
        variants=[('baseline','Default'),('A8_shuffle','A8 timestamp shuffle'),('binned_H','Bin width $H$'),
                  ('binned_3H','Bin width $3H$'),('W30H','History $30H$'),('tau_quarter',r'$\tau_g=H/4$'),
                  ('tau_four',r'$\tau_g=4H$'),('kappa1',r'$\kappa=1$'),('kappa20',r'$\kappa=20$'),
                  ('train_0.25',r'25\% training samples'),('train_0.5',r'50\% training samples')]
        output=[]
        for variant,label in variants:
            cells=[]
            for dataset in ('collegemsg','email','mathoverflow'):
                key=variant
                if variant=='binned_H':key='binned_7' if dataset=='mathoverflow' else 'binned_1'
                if variant=='binned_3H':key='binned_21' if dataset=='mathoverflow' else 'binned_3'
                r=lookup.get((dataset,key,'A4','first'))
                cells.append('$'+number(r['AP_mean'])+r'\pm'+number(r['AP_sd'])+'$' if r else '--')
            output.append([label]+cells)
        text+=table('Exploratory first-link AP of A4 in the auxiliary cutoff panels (mean and sample SD across five sampling seeds). Every row is a separate controlled variant. Large email SD reflects the sparse positive tail. These are weighted sampled-panel estimates, not full-risk-set AP.','tab:auxiliary-sensitivity',['Variant','CollegeMsg','email','MathOverflow'],output)
        output=[]
        for dataset in ('collegemsg','email','mathoverflow'):
            for variant,label in [('A8_shuffle','A8 shuffle'),('W30H','History $30H$'),('train_0.25',r'25\% training')]:
                values=[r for r in paired if r['dataset']==dataset and r['variant']==variant and r['model']=='A4' and r['stratum']=='first']
                if values:
                    r=values[0];output.append([DISPLAY[dataset],label,number(r['AP_difference']),f"[{number(r['lower95'])}, {number(r['upper95'])}]"])
        text+=table('Auxiliary A4 first-link AP changes relative to its default configuration. Intervals resample sampling seeds and shared blocks of two adjacent panel positions, preserving undefined windows. Because the cutoffs are widely separated and there are only four test positions, these are exploratory panel intervals, not dense-calendar confidence intervals.','tab:auxiliary-ci',['Dataset','Variant','Change',r'95\% interval'],output)
        text+='The shuffle and bin-conditioning panels do not establish a consistent cross-network advantage for the finest temporal arrangement. Increasing history length can change both structural coverage and the conditional reference. Horizon-three and horizon-seven CollegeMsg results are stored separately because their outcomes and class prevalences differ from the one-day task. Full support, endpoint-degree, mediator-activity, reference-degeneracy and hard-negative strata are retained in the machine-readable outputs.\n'
        matched=[]
        for dataset in ('collegemsg','email','mathoverflow'):
            records=[]
            for seed in sorted(SEEDS):
                r=load(base/dataset/'baseline'/f'seed{seed}'/'result.json')
                records.extend(x for x in r['matching'] if x['state']==0)
            valid=[r for r in records if r['standardized_difference'] is not None]
            total=sum(r['all_positives'] for r in records);covered=sum(r['matched_positives'] for r in records)
            matched.append([DISPLAY[dataset],f'{len(valid)}/{len(records)}',number(covered/total if total else None,3)])
        text+=table('Support for descriptive first-link residual matching in the default auxiliary panel. Cells use closure and the sum of four endpoint log-activity features, require at least two positive and two negative candidates, and require nondegenerate residual variation. Records are window--seed combinations. Outcome-based cell retention and coarse covariate grouping prevent a causal interpretation.','tab:matched-association',['Dataset','Eligible records','Positive coverage'],matched)
        text+='Matched support is too limited and uneven for a stable confirmation of H1 in these panels. The complete descriptive contrasts are retained in the machine-readable matching files. Their denominator is the inverse-probability-weighted marginal residual standard deviation; under rare positive outcomes the resulting values can be very large and must not be read as a normal significance statistic or a conventional pooled-class effect size.\n'
        text+=r'The completed resource measurements are summarized in Figure~\ref{fig:real-scaling}.'+'\n'
    else:text='The auxiliary mechanism suite is still undergoing its final completion audit; partially completed or superseded configurations are excluded from the reported mechanism comparisons.\n'
    write(dest/'mechanism_results.tex',text)

def sequential_results(dest):
    if (ROOT/'combined_results'/'completion.json').exists():
        write(dest/'sequential_results.tex','Completed Top-Sequential results are incorporated into the common-candidate tables only after the same panel audit as the other comparators.\n');return
    base=ROOT/'topsequential_results';path=base/'manifest.json'
    if not path.exists() or not load(path).get('completed'):
        write(dest/'sequential_results.tex','The complete three-network Top-Sequential primary panel has not yet passed its completion audit.\n');return
    summary=csv_rows(base/'summary.csv');lookup={(r['dataset'],r['state'],r['metric']):r for r in summary}
    output=[]
    for dataset in ('college','email','mathoverflow'):
        output.append([DISPLAY[dataset]]+[number(lookup.get((dataset,state,'AP'),{}).get('mean')) for state in ('overall','first','repeat')])
    text=table('Completed Top-Sequential primary panel with five random-forest seeds and every prescribed test cutoff. CollegeMsg and email use full candidates; MathOverflow uses 100 negatives per source and state. This adapted comparator uses only six training cutoffs.','tab:topsequential',['Dataset','Combined AP','First-link AP','Repeat AP'],output)
    write(dest/'sequential_results.tex',text)

def combined_results(dest):
    base=ROOT/'combined_results';gate=base/'completion.json'
    if not gate.exists():write(dest/'combined_results.tex','The joint comparison audit has not run.\n');return
    audit=load(gate);summary=csv_rows(base/'summary.csv');paired=csv_rows(base/'paired_vs_A4.csv')
    text=f"The common-candidate audit currently admits {audit['complete_method_panels']} of {audit['expected_method_panels']} method--dataset--candidate-protocol panels. Admission requires five seeds, all calendar cutoffs, matching candidate and positive counts, and matching candidate hashes for external sampled comparators. Incomplete panels contribute no accuracy averages.\n"
    for dataset in ('college','email','mathoverflow'):
        for neg in ([100,20,500] if dataset=='mathoverflow' else [0]):
            selected=[r for r in summary if r['dataset']==dataset and int(r['negatives'])==neg]
            if not selected:continue
            lookup={(r['model'],r['state']):r for r in selected};output=[]
            for model in sorted({r['model'] for r in selected}):
                label='Top-Sequential' if model=='TopSequential41_q3_u6_RF' else ('TKDE--TriadApprox' if model=='TKDE_TriadApprox' else tex(model))
                cells=[]
                for state in ('overall','first','repeat'):
                    r=lookup.get((model,state),{})
                    cells.append(ap_cell(r.get('AP_mean',float('nan')),r.get('AP_seed_sd',float('nan'))))
                output.append([label]+cells)
            scope='full known-node candidates' if neg==0 else f'{neg} negative targets per source and risk state'
            text+=table(rf'Completed common-candidate {DISPLAY[dataset]} results: {scope}. AP entries give the mean and sample SD of the five seed-level means over defined test-window values; numerically zero SD is omitted. This table includes only admitted complete comparators. Deterministic scores have no training-seed variation; sampled uncertainty is conditional on the stated approximation settings.',
                        f'tab:joined-{dataset}-{neg}',['Method','Combined AP','First-link AP','Repeat AP'],output)
            if neg not in (0,100):continue
            references={'A0','A1','A3','A5','A6','A6_tree','TKDE_TriadApprox','TopSequential41_q3_u6_RF','TGN','TempME','TPNet','DyGFormer'}
            output=[]
            for r in paired:
                if r['dataset']!=dataset or int(r['negatives'])!=neg or r['state']!='first' or r['reference'] not in references:continue
                label='Top-Sequential' if r['reference']=='TopSequential41_q3_u6_RF' else ('TKDE--TriadApprox' if r['reference']=='TKDE_TriadApprox' else tex(r['reference']))
                output.append([label,'$'+precise_number(r.get('mean_AP_difference'))+'$',f"$[{precise_number(r.get('lower95'))}, {precise_number(r.get('upper95'))}]$"])
            if output:
                text+=table(rf'Paired first-link AP differences for {DISPLAY[dataset]}: A4 minus comparator, so positive values favor A4. Exploratory 95\% intervals use 1000 shared calendar-block resamples of length three and resampled paired seeds; undefined AP windows retain their calendar positions. Full contrast files include the other risk sets and comparators.',
                            f'tab:joined-ci-{dataset}',['Comparator','Difference',r'95\% interval'],output)
            if dataset=='college' and all((m,'first') in lookup for m in ('A0','A4','TKDE_TriadApprox')):
                text+=f"In the completed CollegeMsg first-link comparison, A4 has AP {number(lookup['A4','first']['AP_mean'])}, compared with {number(lookup['A0','first']['AP_mean'])} for A0 and {number(lookup['TKDE_TriadApprox','first']['AP_mean'])} for TKDE--TriadApprox. The paired A4--A0 interval includes zero, whereas the A4--TriadApprox interval is negative. Thus this network does not establish an incremental first-link gain from the calibrated feature over the base readout. The triad result concerns the explicitly specified approximation, not the unavailable original algorithm.\n"
    write(dest/'combined_results.tex',text)

def case_results(dest):
    path=ROOT/'real_case_studies'/'index.json'
    if not path.exists():write(dest/'case_results.tex','Event-level case extraction is pending.\n');return
    cases=load(path);output=[]
    labels={'supported_first_positive':'Supported positive','supported_first_negative':'Supported negative','unsupported_first_positive':'Unsupported positive'}
    for r in cases:
        if 'statistics' not in r:continue
        a=r['statistics']
        output.append([DISPLAY[r['dataset']],labels[r['kind']],number(r['T'],1),number(a['Q'],0),number(a['C'],3),number(a['mu'],3),number(a['Z'],3)])
    text=table('Descriptive first-link cases. Support means Q greater than zero, regardless of whether a time-respecting path is observed. Each type is selected at its earliest eligible test cutoff; supported cases maximize Z within the stated outcome class. Outcomes are used for case selection, so these examples are not an independent performance test. Saved event and mediator terms independently reproduce the sparse aggregates.',
               'tab:event-cases',['Dataset','Case type','$T$','$Q$','$C$',r'$\mu$','$Z$'],output)
    write(dest/'case_results.tex',text)

def verification_results(dest):
    path=ROOT/'verification_audit.json'
    if not path.exists():write(dest/'verification_results.tex','The extended test audit is pending.\n');return
    r=load(path)
    if r.get('successful'):
        text=f"The recorded extended numerical and protocol suite passed {r['tests_run']} tests, including exact sparse aggregates, bin-conditioned moments, author-feature comparisons, forecast freezing, approximation aggregation and result-completion gates. Test identifiers and source hashes are stored in the verification audit. Separate author-encoder audits verify finite gradients, query-state immutability and the stated semantics-preserving optimizations.\n"
    else:text='The recorded extended suite has unresolved failures; its audit must be resolved before treating the implementation as verified.\n'
    write(dest/'verification_results.tex',text)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--skip-plots',action='store_true');args=p.parse_args()
    dest=PAPER/'generated';dest.mkdir(exist_ok=True)
    if not args.skip_plots or not (dest/'applicability_results.tex').exists():applicability(dest)
    data_results(dest);combined_results(dest);status=real_results(dest);mechanism_results(dest);case_results(dest);sequential_results(dest);verification_results(dest)
    report={'refreshed_utc':datetime.now(timezone.utc).isoformat(),'main_panels':status,
            'policy':'Only completed required seed/window panels enter primary metric tables; pending work is never a result.'}
    write(ROOT/'report_status.json',json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
