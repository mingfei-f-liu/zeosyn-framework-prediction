"""Audit the frozen grouped development/test split and rotating validation folds."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from zeosyn.features import FOLD, GROUP


def audit(data,out,test_history=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    assert len(data)==6408 and data.row_id.is_unique
    for column in [GROUP,'doi_key','observed_input_key']:
        assert data.groupby(column)[FOLD].nunique().eq(1).all(),column
    labels=sorted(data.framework.unique())
    folds=sorted(set(data[FOLD])-{0})
    assert len(labels)==10 and folds==list(range(1,len(folds)+1))
    dev=data[data[FOLD].gt(0)]
    test=data[data[FOLD].eq(0)]
    ratio_rows=[]
    class_rows=[]
    for fold in folds:
        frames={'train':dev[dev[FOLD].ne(fold)],'validation':dev[dev[FOLD].eq(fold)],'test':test}
        row={'validation_fold':fold}
        for role,frame in frames.items():
            row[f'{role}_recipes']=len(frame)
            row[f'{role}_percent']=100*len(frame)/len(data)
            row[f'{role}_groups']=frame[GROUP].nunique()
            assert set(frame.framework)==set(labels)
            for label,part in frame.groupby('framework'):
                group_sizes=part.groupby(GROUP).size()
                class_rows.append(dict(validation_fold=fold,role=role,framework=label,
                    recipes=len(part),percent_within_role=100*len(part)/len(frame),
                    source_groups=len(group_sizes),papers=part.doi_key.nunique(),
                    largest_group_recipes=int(group_sizes.max())))
        for a,b in [('train','validation'),('train','test'),('validation','test')]:
            for key in ['row_id',GROUP,'doi_key','observed_input_key']:
                assert set(frames[a][key]).isdisjoint(frames[b][key]),(fold,a,b,key)
        ratio_rows.append(row)
    ratios=pd.DataFrame(ratio_rows)
    support=pd.DataFrame(class_rows)
    ratios.to_csv(out/'split_ratios.csv',index=False)
    support.to_csv(out/'class_support_by_fold.csv',index=False)
    data[['row_id','framework',GROUP,'doi_key',FOLD]].assign(
        partition=np.where(data[FOLD].eq(0),'reserved_test','development')).to_csv(out/'main_assignments.csv',index=False)
    summary=dict(passed=True,total_recipes=len(data),development_recipes=len(dev),reserved_test_recipes=len(test),
        development_percent=100*len(dev)/len(data),reserved_test_percent=100*len(test)/len(data),
        validation=f'{len(folds)} rotating fixed grouped folds within development; all publication years are eligible',
        validation_folds=len(folds),
        per_rotation_ratio_approx=('60% training / 20% validation / 20% reserved test' if len(folds)==4
                                  else '50% training / 25% validation / 25% reserved test'),
        final_refit_ratio=f'{100*len(dev)/len(data):.4f}% development training / {100*len(test)/len(data):.4f}% reserved test',
        minimum_training_class_recipes=int(support[support.role.eq('train')].recipes.min()),
        minimum_validation_class_recipes=int(support[support.role.eq('validation')].recipes.min()),
        minimum_test_class_recipes=int(support[support.role.eq('test')].recipes.min()),
        all_ten_classes_in_every_partition=True,source_groups_papers_and_matching_recipes_disjoint=True,
        test_history=test_history or 'Existing reserved benchmark was inspected in earlier model comparisons; not a newly untouched test',
        ratio_note='Whole source groups take priority over exact recipe percentages.')
    (out/'split_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(ratios.to_string(index=False))
    return ratios,support,summary


def figures(ratios,support,summary,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    navy,teal,orange='#193F55','#00858C','#B97432'
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(10,4.5),gridspec_kw={'height_ratios':[1,1]})
    first=ratios.iloc[0]
    for ax,values,colors,labels in [
        (axes[0],[first.train_recipes,first.validation_recipes,first.test_recipes],[navy,teal,orange],
         ['Training fold','Validation fold','Reserved test']),
        (axes[1],[summary['development_recipes'],summary['reserved_test_recipes']],[navy,orange],
         ['Final training after model selection','Reserved test'])]:
        left=0
        for value,color,label in zip(values,colors,labels):
            ax.barh([0],[value],left=left,height=.6,color=color)
            ax.text(left+value/2,0,f'{label}\n{int(value):,} ({100*value/6408:.2f}%)',
                    color='white',ha='center',va='center',fontsize=11)
            left+=value
        ax.set(xlim=(0,6408),yticks=[])
        ax.spines[['left','bottom']].set_visible(False)
        ax.set_xticks([])
    axes[0].set_title(f"Grouped validation: one of {summary.get('validation_folds',3)} rotations",loc='left',fontweight='bold',color=navy)
    axes[1].set_title('Final fit and test after the model choice is locked',loc='left',fontweight='bold',color=navy)
    fig.suptitle('Publication and matching-recipe groups stay together',fontweight='bold',fontsize=16,color=navy)
    fig.text(.5,.035,f"The same {summary['reserved_test_recipes']:,} test recipes stay outside all development folds. "
             'Publication years are mixed within the grouped partitions.',ha='center',fontsize=10,color='#526370')
    fig.tight_layout(rect=(0,.09,1,.91))
    save(fig,out,'grouped_split_workflow')
    example=support[support.validation_fold.eq(1)].pivot(index='framework',columns='role',values='recipes')
    example=example.loc[example.sum(1).sort_values(ascending=False).index]
    fig,ax=plt.subplots(figsize=(10,4.6))
    x=np.arange(len(example))
    for offset,role,color in [(-.25,'train',navy),(0,'validation',teal),(.25,'test',orange)]:
        bars=ax.bar(x+offset,example[role],width=.23,color=color,label=role.title())
        ax.bar_label(bars,padding=2,fontsize=8)
    ax.set_xticks(x,example.index)
    ax.set(ylabel='Recipes',ylim=(0,example.to_numpy().max()*1.16))
    ax.legend(frameon=False,ncol=3)
    ax.set_title('All ten classes appear in training, validation and test',fontweight='bold',color=navy,pad=14)
    ax.set_axisbelow(True);ax.yaxis.grid(color='#E5EBEE')
    fig.text(.5,.02,'Validation fold 1 shown; class support for every rotation is exported in class_support_by_fold.csv.',ha='center',fontsize=9,color='#526370')
    fig.tight_layout(rect=(0,.045,1,1))
    save(fig,out,'grouped_class_coverage')


def save(fig,out,name):
    for extension in ['png','pdf','svg']:
        fig.savefig(out/f'{name}.{extension}',dpi=260,bbox_inches='tight',facecolor='white')
    plt.close(fig)
