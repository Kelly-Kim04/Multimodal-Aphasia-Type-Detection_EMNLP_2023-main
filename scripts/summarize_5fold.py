import argparse 
import csv 
import statistics 
from pathlib import Path 



"""
Purpose: Experiment or analysis utilities and helpers.
Terms: run = a single training/evaluation execution; fold = cross-validation split.
"""

"""
Utility script to summarize cross-validation outputs.
Purpose: collect per-fold result files, compute aggregate metrics, and export compact summary tables.
Key terms: mean = average across folds; std = variability across folds.
"""

def parse_metrics (csv_path :Path ):
    with csv_path .open ("r",newline ="")as f :
        rows =list (csv .DictReader (f ))
    if not rows :
        raise ValueError (f"Empty csv: {csv_path }")

    split =int (float (rows [0 ]["split"]))
    save =rows [0 ].get ("save","")
    y_col =rows [0 ].get ("y_col","")

    metrics ={}
    for row in rows :
        cat =row ["category"]
        if cat =="accuracy":
            metrics ["accuracy"]=float (row ["precision"])
        elif cat =="macro avg":
            metrics ["macro_f1"]=float (row ["f1-score"])
            metrics ["macro_precision"]=float (row ["precision"])
            metrics ["macro_recall"]=float (row ["recall"])
        elif cat =="weighted avg":
            metrics ["weighted_f1"]=float (row ["f1-score"])
            metrics ["weighted_precision"]=float (row ["precision"])
            metrics ["weighted_recall"]=float (row ["recall"])

    needed ={"accuracy","macro_f1","weighted_f1"}
    missing =needed -set (metrics .keys ())
    if missing :
        raise ValueError (f"Missing metrics {missing } in {csv_path }")

    return {
    "path":str (csv_path ),
    "split":split ,
    "save":save ,
    "y_col":y_col ,
    **metrics ,
    }


def mean_std (values ):
    if len (values )==1 :
        return values [0 ],0.0 
    return statistics .mean (values ),statistics .stdev (values )


def main ():
    parser =argparse .ArgumentParser ()
    parser .add_argument ("--result-dir",default ="_result")
    parser .add_argument ("--glob",default ="*.csv")
    parser .add_argument ("--expected-folds",type =int ,default =5 )
    parser .add_argument ("--out-csv",default =None )
    args =parser .parse_args ()

    result_dir =Path (args .result_dir )
    files =sorted (result_dir .glob (args .glob ))
    if not files :
        raise SystemExit (f"No files found: {result_dir /args .glob }")

    parsed =[]
    for p in files :
        try :
            parsed .append (parse_metrics (p ))
        except Exception as e :
            print (f"[WARN] skipping {p }: {e }")

    if not parsed :
        raise SystemExit ("No valid result files.")


    by_split ={}
    for item in parsed :
        split =item ["split"]
        mtime =Path (item ["path"]).stat ().st_mtime 
        if split not in by_split or mtime >by_split [split ][0 ]:
            by_split [split ]=(mtime ,item )

    selected =[by_split [k ][1 ]for k in sorted (by_split .keys ())]
    found_splits =[x ["split"]for x in selected ]
    missing_splits =[s for s in range (args .expected_folds )if s not in found_splits ]

    print ("Selected files (latest per split):")
    for x in selected :
        print (f"  split={x ['split']}  {x ['path']}")

    if missing_splits :
        print (f"[WARN] Missing splits: {missing_splits }")

    print ("\nPer-fold metrics")
    print ("split,accuracy,macro_f1,weighted_f1")
    for x in selected :
        print (f"{x ['split']},{x ['accuracy']:.6f},{x ['macro_f1']:.6f},{x ['weighted_f1']:.6f}")

    acc_vals =[x ["accuracy"]for x in selected ]
    macro_vals =[x ["macro_f1"]for x in selected ]
    weighted_vals =[x ["weighted_f1"]for x in selected ]

    acc_mean ,acc_std =mean_std (acc_vals )
    macro_mean ,macro_std =mean_std (macro_vals )
    weighted_mean ,weighted_std =mean_std (weighted_vals )

    print ("\nSummary (mean ± std)")
    print (f"accuracy    : {acc_mean :.6f} ± {acc_std :.6f}")
    print (f"macro_f1    : {macro_mean :.6f} ± {macro_std :.6f}")
    print (f"weighted_f1 : {weighted_mean :.6f} ± {weighted_std :.6f}")

    if args .out_csv :
        out_path =Path (args .out_csv )
        out_path .parent .mkdir (parents =True ,exist_ok =True )
        with out_path .open ("w",newline ="")as f :
            w =csv .writer (f )
            w .writerow (["split","accuracy","macro_f1","weighted_f1","path"])
            for x in selected :
                w .writerow ([x ["split"],x ["accuracy"],x ["macro_f1"],x ["weighted_f1"],x ["path"]])
            w .writerow ([])
            w .writerow (["metric","mean","std"])
            w .writerow (["accuracy",acc_mean ,acc_std ])
            w .writerow (["macro_f1",macro_mean ,macro_std ])
            w .writerow (["weighted_f1",weighted_mean ,weighted_std ])
        print (f"\nSaved summary csv: {out_path }")


if __name__ =="__main__":
    main ()
