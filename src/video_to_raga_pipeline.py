
"""
Video-to-Raga Pipeline: Dataset Build + Training

Complete pipeline that:
1. Loads raga-to-rasa mappings and auto-discovers video folders
2. Detects scenes and extracts CLIP features, motion, color, and optional face emotion
3. Builds a labeled dataset (training_dataset.csv)
4. Trains a multi-task neural network model

Edit VIDEO_ROOT, RAGA_JSON, and WORK_DIR in main() before running.
"""

import subprocess
import sys
import os
import csv
import json


def install_dependencies ():
    """Check and report on required packages."""
    import subprocess
    import sys

    print ("Checking dependencies...")
    required =["pandas","numpy","opencv-python","torch","scikit-learn","open_clip_torch","scenedetect","pillow"]
    missing =[]

    for pkg in required :
        try :
            __import__ (pkg .replace ("-","_"))
            print (f"  ✓ {pkg }")
        except ImportError :
            print (f"  ✗ {pkg } MISSING")
            missing .append (pkg )

    if missing :
        print ("\n"+"="*70 )
        print ("MISSING PACKAGES - Please install manually:")
        print ("="*70 )
        print ("\nRun this command in terminal:\n")
        print ("pip install pandas numpy opencv-python scikit-learn pillow \\")
        print ("  torch torchvision open-clip-torch 'scenedetect[opencv]'")
        print ("\nOptional (for face-emotion detection):")
        print ("  pip install deepface")
        print ("\nThen run this script again.")
        print ("="*70 )
        sys .exit (1 )

    print ("\n✓ All dependencies available!\n")






def load_raga_kb (path ):
    """
    Robust loader -- handles every shape we've seen so far:
      1) {"raga_rasa_lookup": {"bhairav": {...}, ...}}   <- your real file
      2) {"bhairav": {...}, "yaman": {...}}               <- unwrapped dict
      3) [{"raga": "Bhairav", "rasa_primary": "shanti"}, ...]  <- list-of-dict
    Returns a dict keyed by LOWERCASE raga name -> info dict with at least
    'rasa_primary' (and 'time_of_day' / 'rasa_secondary' if present).
    """
    import json
    with open (path ,encoding ="utf-8")as f :
        raw =json .load (f )

    if isinstance (raw ,dict )and "raga_rasa_lookup"in raw :
        raw =raw ["raga_rasa_lookup"]

    kb ={}
    if isinstance (raw ,dict ):
        for k ,v in raw .items ():
            key =k .strip ().lower ()
            kb [key ]=v
    elif isinstance (raw ,list ):
        for item in raw :
            if isinstance (item ,dict )and "raga"in item :
                key =item ["raga"].strip ().lower ()
                kb [key ]=item
    else :
        raise ValueError (f"Unrecognized JSON shape in {path }: {type (raw )}")

    return kb


def normalize (name ):
    return name .strip ().lower ()


def detect_scenes (video_path ,min_scene_len_sec =2.0 ,threshold =27.0 ):
    """
    Returns a list of (start_seconds, end_seconds) tuples.
    Falls back to a single whole-video segment if scene detection finds
    nothing (e.g. very short or visually static clips) or errors out.
    """
    import cv2
    from scenedetect import detect ,ContentDetector

    try :
        scene_list =detect (video_path ,ContentDetector (threshold =threshold ))
    except Exception as e :
        print (f"  scene detection failed for {video_path }: {e }")
        scene_list =[]

    if not scene_list :
        cap =cv2 .VideoCapture (video_path )
        fps =cap .get (cv2 .CAP_PROP_FPS )or 25.0
        total_frames =cap .get (cv2 .CAP_PROP_FRAME_COUNT )or 0
        cap .release ()
        duration =total_frames /fps if fps else 0.0
        return [(0.0 ,duration )]if duration >0 else []

    scenes =[]
    for s ,e in scene_list :
        start ,end =s .get_seconds (),e .get_seconds ()
        if end -start >=min_scene_len_sec :
            scenes .append ((start ,end ))


    return scenes if scenes else [(s .get_seconds (),e .get_seconds ())for s ,e in scene_list ]


def extract_frames (video_path ,start_time ,end_time ,n_frames =8 ):
    """Uniformly sample n_frames between start_time and end_time (seconds)."""
    import cv2
    import numpy as np

    cap =cv2 .VideoCapture (video_path )
    fps =cap .get (cv2 .CAP_PROP_FPS )or 25.0
    timestamps =np .linspace (start_time ,max (end_time ,start_time +0.1 ),n_frames )
    frames =[]
    for t in timestamps :
        frame_idx =int (t *fps )
        cap .set (cv2 .CAP_PROP_POS_FRAMES ,frame_idx )
        ok ,frame =cap .read ()
        if ok :
            frames .append (cv2 .cvtColor (frame ,cv2 .COLOR_BGR2RGB ))
    cap .release ()
    return frames


class SceneRasaScorer :
    """Zero-shot CLIP scorer: how well each frame matches each rasa's text prompts."""

    RASA_LIST =[
    "shringara","hasya","karuna","raudra","veera",
    "bhayanaka","bibhatsa","adbhuta","shanti",
    ]

    RASA_PROMPTS ={
    "shringara":["a romantic and loving scene","a scene of beauty and attraction"],
    "hasya":["a comic and playful scene","a scene full of laughter and fun"],
    "karuna":["a sorrowful and grieving scene","a scene of loss and sadness"],
    "raudra":["a scene full of anger and fury","a violent, enraged confrontation"],
    "veera":["a heroic and triumphant scene","a scene of courage and valor"],
    "bhayanaka":["a frightening and terrifying scene","a scene of fear and dread"],
    "bibhatsa":["a disgusting and repulsive scene","a scene of decay and revulsion"],
    "adbhuta":["a scene of wonder and amazement","an astonishing, marvelous scene"],
    "shanti":["a peaceful and serene scene","a calm, tranquil, meditative scene"],
    }

    def __init__ (self ,model_name ="ViT-B-32",pretrained ="openai",device =None ):
        import torch
        import open_clip

        self .device =device or ("cuda"if torch .cuda .is_available ()else "cpu")
        self .model ,_ ,self .preprocess =open_clip .create_model_and_transforms (
        model_name ,pretrained =pretrained
        )
        self .model .to (self .device ).eval ()
        self .tokenizer =open_clip .get_tokenizer (model_name )

        with torch .no_grad ():
            self .rasa_text_embeds ={}
            for rasa ,prompts in self .RASA_PROMPTS .items ():
                tokens =self .tokenizer (prompts ).to (self .device )
                embeds =self .model .encode_text (tokens )
                embeds =embeds /embeds .norm (dim =-1 ,keepdim =True )
                self .rasa_text_embeds [rasa ]=embeds .mean (dim =0 )

    def score (self ,frames ):
        """Returns dict rasa -> score in [0, 1], softmax over CLIP similarities."""
        import torch
        from PIL import Image

        with torch .no_grad ():
            imgs =torch .stack (
            [self .preprocess (Image .fromarray (f ))for f in frames ]
            ).to (self .device )
            img_embeds =self .model .encode_image (imgs )
            img_embeds =img_embeds /img_embeds .norm (dim =-1 ,keepdim =True )
            frame_embed =img_embeds .mean (dim =0 )

            sims =torch .stack (
            [frame_embed @self .rasa_text_embeds [r ]for r in self .RASA_LIST ]
            )
            probs =torch .softmax (sims *100.0 ,dim =0 )

        return {r :float (p )for r ,p in zip (self .RASA_LIST ,probs )}


def compute_motion_energy (frames ):
    """Mean frame-to-frame absolute difference, normalized to ~[0, 1]."""
    import cv2
    import numpy as np

    if len (frames )<2 :
        return 0.0
    diffs =[]
    for i in range (1 ,len (frames )):
        g1 =cv2 .cvtColor (frames [i -1 ],cv2 .COLOR_RGB2GRAY ).astype (np .float32 )
        g2 =cv2 .cvtColor (frames [i ],cv2 .COLOR_RGB2GRAY ).astype (np .float32 )
        diffs .append (np .mean (np .abs (g2 -g1 )))
    return float (np .mean (diffs )/255.0 )


def compute_color_stats (frames ):
    """Color brightness/saturation from HSV, warmth from R-B balance."""
    import cv2
    import numpy as np

    brightness ,saturation ,warmth =[],[],[]
    for f in frames :
        hsv =cv2 .cvtColor (f ,cv2 .COLOR_RGB2HSV ).astype (np .float32 )
        brightness .append (hsv [:,:,2 ].mean ()/255.0 )
        saturation .append (hsv [:,:,1 ].mean ()/255.0 )
        r_mean =f [:,:,0 ].astype (np .float32 ).mean ()
        b_mean =f [:,:,2 ].astype (np .float32 ).mean ()
        warmth .append (((r_mean -b_mean )/255.0 +1 )/2 )
    return {
    "brightness":float (np .mean (brightness )),
    "saturation":float (np .mean (saturation )),
    "warmth":float (np .mean (warmth )),
    }


_EMOTION_TO_RASA_DEFAULT ={
"happy":"hasya","sad":"karuna","angry":"raudra","fear":"bhayanaka",
"surprise":"adbhuta","disgust":"bibhatsa","neutral":"shanti",
}


def _load_emotion_to_rasa (path ="emotion-to-rasa.json"):
    """Load emotion to rasa mapping from JSON file."""
    import json
    import os

    if os .path .exists (path ):
        with open (path ,encoding ="utf-8")as f :
            return json .load (f )
    return _EMOTION_TO_RASA_DEFAULT


def face_rasa_scores (frames ,rasa_list ):
    """Extract face emotion and map to rasa scores."""
    try :
        from deepface import DeepFace
    except Exception :
        return None ,None

    EMOTION_TO_RASA =_load_emotion_to_rasa ()
    all_probs =[]
    for frame in frames :
        try :
            result =DeepFace .analyze (frame ,actions =["emotion"],enforce_detection =True )
            all_probs .append (result [0 ]["emotion"])
        except Exception :
            continue

    if not all_probs :
        return None ,None

    avg_probs ={e :sum (p [e ]for p in all_probs )/len (all_probs )for e in all_probs [0 ]}
    dominant_emotion =max (avg_probs ,key =avg_probs .get )

    rasa_scores ={r :0.0 for r in rasa_list }
    for emotion ,pct in avg_probs .items ():
        target_rasa =EMOTION_TO_RASA .get (emotion )
        if target_rasa in rasa_scores :
            rasa_scores [target_rasa ]+=pct /100

    total =sum (rasa_scores .values ())or 1.0
    return {r :v /total for r ,v in rasa_scores .items ()},dominant_emotion


def main ():
    """Run the full Video-to-Raga pipeline."""
    import pandas as pd
    import numpy as np
    import torch
    from torch .utils .data import Dataset ,DataLoader
    from sklearn .preprocessing import LabelEncoder
    from sklearn .model_selection import train_test_split
    import torch .nn as nn

    print ("="*70 )
    print ("VIDEO-TO-RAGA PIPELINE")
    print ("="*70 )




    print ("\n[STAGE 1] Loading config and raga knowledge base...")

    VIDEO_ROOT ="Raga"
    RAGA_JSON ="raga-to-rasa.json"
    WORK_DIR ="raga_output"

    os .makedirs (WORK_DIR ,exist_ok =True )

    raga_kb =load_raga_kb (RAGA_JSON )
    print (f"Loaded {len (raga_kb )} ragas from {RAGA_JSON }")

    folder_ragas =sorted (
    d for d in os .listdir (VIDEO_ROOT )
    if os .path .isdir (os .path .join (VIDEO_ROOT ,d ))
    )
    print (f"Found {len (folder_ragas )} raga folders: {folder_ragas }")

    found_ragas ,missing_ragas =[],[]
    for raga in folder_ragas :
        key =normalize (raga )
        entry =raga_kb .get (key )
        if entry is None or not entry .get ("rasa_primary"):
            missing_ragas .append (raga )
        else :
            found_ragas .append (raga )

    print (f"Usable ragas: {found_ragas }")
    if missing_ragas :
        print (f"Skipping (not in KB): {missing_ragas }")

    manifest_path =os .path .join (WORK_DIR ,"video_manifest.csv")
    rows =[]
    for raga in found_ragas :
        raga_dir =os .path .join (VIDEO_ROOT ,raga )
        for fname in os .listdir (raga_dir ):
            if fname .lower ().endswith ((".mp4",".mov",".avi",".mkv")):
                rows .append ({"video_path":os .path .join (raga_dir ,fname ),"raga":raga })

    with open (manifest_path ,"w",newline ="",encoding ="utf-8")as f :
        writer =csv .DictWriter (f ,fieldnames =["video_path","raga"])
        writer .writeheader ()
        writer .writerows (rows )

    print (f"Wrote manifest: {len (rows )} videos → {manifest_path }")




    print ("\n[STAGE 2] Initializing CLIP scorer...")

    RASA_LIST =SceneRasaScorer .RASA_LIST
    clip_scorer =SceneRasaScorer ()
    USE_FACE =True




    print ("\n[STAGE 3] Building dataset from videos...")

    dataset_path =os .path .join (WORK_DIR ,"training_dataset.csv")
    fieldnames =(
    ["video_path","raga","rasa_label","start_time","end_time",
    "motion_energy","brightness","saturation","warmth","face_detected"]
    +[f"clip_{r }"for r in RASA_LIST ]
    +[f"face_{r }"for r in RASA_LIST ]
    )

    manifest_df =pd .read_csv (manifest_path )
    total_rows =0

    with open (dataset_path ,"w",newline ="",encoding ="utf-8")as outf :
        writer =csv .DictWriter (outf ,fieldnames =fieldnames )
        writer .writeheader ()

        for _ ,entry in manifest_df .iterrows ():
            video_path ,raga =entry ["video_path"],entry ["raga"]
            rasa_label =raga_kb [normalize (raga )]["rasa_primary"]

            print (f"  Processing: {os .path .basename (video_path )}")
            scenes =detect_scenes (video_path ,min_scene_len_sec =2.0 )
            if not scenes :
                print ("    → Skip")
                continue

            for start ,end in scenes :
                frames =extract_frames (video_path ,start ,end )
                if len (frames )<2 :
                    continue

                clip_scores =clip_scorer .score (frames )
                motion_energy =compute_motion_energy (frames )
                color_stats =compute_color_stats (frames )
                face_scores ,_ =face_rasa_scores (frames ,RASA_LIST )if USE_FACE else (None ,None )

                row ={
                "video_path":video_path ,
                "raga":raga ,
                "rasa_label":rasa_label ,
                "start_time":round (start ,2 ),
                "end_time":round (end ,2 ),
                "motion_energy":round (motion_energy ,4 ),
                "brightness":round (color_stats ["brightness"],4 ),
                "saturation":round (color_stats ["saturation"],4 ),
                "warmth":round (color_stats ["warmth"],4 ),
                "face_detected":face_scores is not None ,
                }
                for r in RASA_LIST :
                    row [f"clip_{r }"]=round (clip_scores [r ],4 )
                for r in RASA_LIST :
                    row [f"face_{r }"]=round (face_scores [r ],4 )if face_scores else 0.0

                writer .writerow (row )
                total_rows +=1

    print (f"Wrote dataset: {total_rows } segments → {dataset_path }")




    print ("\n[STAGE 4] Preparing training data...")

    df =pd .read_csv (dataset_path )

    MIN_PER_CLASS =6
    counts =df ["raga"].value_counts ()
    keep_ragas =counts [counts >=MIN_PER_CLASS ].index .tolist ()
    dropped =sorted (set (counts .index )-set (keep_ragas ))
    if dropped :
        print (f"Dropped (< {MIN_PER_CLASS } segments): {dropped }")
    df =df [df ["raga"].isin (keep_ragas )].reset_index (drop =True )

    feature_cols =(
    [f"clip_{r }"for r in RASA_LIST ]
    +[f"face_{r }"for r in RASA_LIST ]
    +["motion_energy","brightness","saturation","warmth"]
    )

    raga_enc =LabelEncoder ().fit (df ["raga"])
    rasa_enc =LabelEncoder ().fit (df ["rasa_label"])
    df ["raga_idx"]=raga_enc .transform (df ["raga"])
    df ["rasa_idx"]=rasa_enc .transform (df ["rasa_label"])

    n_raga ,n_rasa =len (raga_enc .classes_ ),len (rasa_enc .classes_ )
    print (f"Training on {n_raga } raga classes: {list (raga_enc .classes_ )}")
    print (f"Total segments: {len (df )}")

    train_df ,val_df =train_test_split (
    df ,test_size =0.2 ,stratify =df ["raga_idx"],random_state =42
    )

    class RagaSegmentDataset (Dataset ):
        def __init__ (self ,frame ):
            self .X =frame [feature_cols ].values .astype (np .float32 )
            self .raga =frame ["raga_idx"].values .astype (np .int64 )
            self .rasa =frame ["rasa_idx"].values .astype (np .int64 )

        def __len__ (self ):
            return len (self .X )

        def __getitem__ (self ,i ):
            return {
            "x":torch .tensor (self .X [i ]),
            "raga":torch .tensor (self .raga [i ]),
            "rasa":torch .tensor (self .rasa [i ]),
            }

    train_loader =DataLoader (RagaSegmentDataset (train_df ),batch_size =16 ,shuffle =True )
    val_loader =DataLoader (RagaSegmentDataset (val_df ),batch_size =16 )




    print ("\n[STAGE 5] Training model...")

    device ="cuda"if torch .cuda .is_available ()else "cpu"
    print (f"Using device: {device }")
    in_dim =len (feature_cols )

    class RagaClassifier (nn .Module ):
        def __init__ (self ,in_dim ,n_rasa ,n_raga ,hidden =64 ):
            super ().__init__ ()
            self .trunk =nn .Sequential (nn .Linear (in_dim ,hidden ),nn .ReLU (),nn .Dropout (0.3 ))
            self .rasa_head =nn .Linear (hidden ,n_rasa )
            self .raga_head =nn .Linear (hidden +n_rasa ,n_raga )

        def forward (self ,x ):
            h =self .trunk (x )
            rasa_logits =self .rasa_head (h )
            raga_logits =self .raga_head (torch .cat ([h ,rasa_logits .softmax (-1 )],dim =-1 ))
            return rasa_logits ,raga_logits

    model =RagaClassifier (in_dim ,n_rasa ,n_raga ).to (device )
    opt =torch .optim .AdamW (model .parameters (),lr =1e-3 ,weight_decay =1e-4 )
    loss_fn =nn .CrossEntropyLoss ()

    def topk_accuracy (logits ,targets ,k ):
        k =min (k ,logits .shape [-1 ])
        topk =logits .topk (k ,dim =-1 ).indices
        return (topk ==targets .unsqueeze (1 )).any (dim =1 ).float ().mean ().item ()

    def evaluate (loader ):
        model .eval ()
        top1 ,top3 ,n =0.0 ,0.0 ,0
        with torch .no_grad ():
            for batch in loader :
                x =batch ["x"].to (device )
                _ ,raga_logits =model (x )
                bs =x .shape [0 ]
                top1 +=topk_accuracy (raga_logits ,batch ["raga"].to (device ),1 )*bs
                top3 +=topk_accuracy (raga_logits ,batch ["raga"].to (device ),3 )*bs
                n +=bs
        return top1 /n ,top3 /n

    EPOCHS =60
    for epoch in range (EPOCHS ):
        model .train ()
        for batch in train_loader :
            x =batch ["x"].to (device )
            rasa_logits ,raga_logits =model (x )
            loss =(
            loss_fn (rasa_logits ,batch ["rasa"].to (device ))
            +2.0 *loss_fn (raga_logits ,batch ["raga"].to (device ))
            )
            opt .zero_grad ()
            loss .backward ()
            opt .step ()

        if epoch %5 ==0 or epoch ==EPOCHS -1 :
            top1 ,top3 =evaluate (val_loader )
            print (f"  epoch {epoch :3d}  val_top1={top1 :.3f}  val_top3={top3 :.3f}")




    print ("\n[DONE] Saving results...")

    torch .save (
    {
    "model_state":model .state_dict (),
    "in_dim":in_dim ,
    "n_rasa":n_rasa ,
    "n_raga":n_raga ,
    "feature_cols":feature_cols ,
    "raga_classes":list (raga_enc .classes_ ),
    "rasa_classes":list (rasa_enc .classes_ ),
    },
    os .path .join (WORK_DIR ,"raga_classifier.pt"),
    )
    print (f"Model saved: {os .path .join (WORK_DIR ,'raga_classifier.pt')}")
    print (f"Dataset: {dataset_path }")
    print (f"Output: {WORK_DIR }")
    print ("\n"+"="*70 )
    print ("Pipeline complete!")
    print ("="*70 )


if __name__ =="__main__":
    try :
        install_dependencies ()
        main ()
    except KeyboardInterrupt :
        print ("\n\nInterrupted.")
        sys .exit (130 )
    except Exception as e :
        print (f"\n\nError: {e }")
        import traceback
        traceback .print_exc ()
        sys .exit (1 )
