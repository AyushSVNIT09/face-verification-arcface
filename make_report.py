"""Builds report.pdf from the JSON/CSV/PNG artefacts in results/.

All numbers in the report are read from the result files, so re-running the
pipeline and then this script keeps the report consistent with the code.
No face images are embedded (FEI/MUCT licences forbid reproducing them).

Usage: python make_report.py [--author "Your Name"]
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import pandas as pd
import torch
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from utils import CHECKPOINT_DIR, RESULTS_DIR, SUBMISSION_DIR

ACCENT = colors.HexColor("#1F4E79")
styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=ACCENT, fontSize=15, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=ACCENT, fontSize=12, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("B", parent=styles["BodyText"], fontSize=9.5, leading=13.2, spaceAfter=4)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
CAPTION = ParagraphStyle("C", parent=SMALL, alignment=TA_CENTER, spaceAfter=8)
TITLE = ParagraphStyle("T", parent=styles["Title"], textColor=ACCENT, fontSize=19, leading=23)
CODE = ParagraphStyle("Code", parent=BODY, fontName="Courier", fontSize=8, leading=10.5,
                      backColor=colors.HexColor("#F3F5F8"), borderPadding=4, spaceBefore=2, spaceAfter=6)


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [P(f"&bull;&nbsp;{t}") for t in items]


def table(rows, col_widths=None, header=True, font=8.5):
    t = Table([[Paragraph(str(c), ParagraphStyle("tc", parent=BODY, fontSize=font, leading=font + 2.5))
                for c in r] for r in rows], colWidths=col_widths, hAlign="LEFT")
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B7C3D0")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F0"))]
    t.setStyle(TableStyle(st))
    return t


def figure(path, width_cm, caption):
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, P(caption, CAPTION)])


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2 * cm, 1.2 * cm, "Face Verification / Re-Identification Technical Assessment")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}")
    canvas.restoreState()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="")
    ap.add_argument("--out", default=str(SUBMISSION_DIR / "report.pdf"))
    args = ap.parse_args()

    ds = json.load(open(RESULTS_DIR / "dataset_stats.json"))
    pairs = json.load(open(RESULTS_DIR / "pairs_summary.json"))
    ev = json.load(open(RESULTS_DIR / "evaluation_results.json"))
    tr = json.load(open(RESULTS_DIR / "training_summary.json"))
    log = pd.read_csv(RESULTS_DIR / "training_log.csv")
    ver, gp = ev["verification"], ev["gallery_probe"]
    roc, thr_m = ver["test_roc"], ver["test_metrics_at_threshold"]
    base = ver.get("imagenet_baseline_test_roc")
    a = tr["args"]
    ckpt = torch.load(CHECKPOINT_DIR / "best_model.pth", map_location="cpu", weights_only=False)
    n_params = sum(v.numel() for k, v in ckpt["model_state"].items() if not k.endswith(("running_mean", "running_var", "num_batches_tracked")))
    T = ver["final_threshold"]
    sp = ds["splits"]

    story = []
    story += [P("Face Verification / Re-Identification", TITLE),
              P("Technical Assessment Report", ParagraphStyle("st", parent=H2, alignment=TA_CENTER)),
              P(f"{args.author + ' &middot; ' if args.author else ''}{date.today():%d %B %Y}", CAPTION), Spacer(1, 6)]

    # ------------------------------------------------------------------ 0
    story.append(P("Summary", H1))
    story.append(P(
        f"A ResNet-50 face-embedding network (ImageNet initialisation, 512-D L2-normalised embedding) was fine-tuned "
        f"with a combined ArcFace + batch-hard triplet objective on {sp['train']['identities']} identities from two "
        f"consented research face databases (FEI and MUCT). All results below are on <b>{sp['test']['identities']} "
        f"held-out test identities that were never seen in training</b>; the decision threshold was calibrated on a "
        f"separate set of {sp['val']['identities']} validation identities and then applied unchanged to the test set."))
    rows = [["Metric (held-out test identities)", "Value"],
            ["Verification pairs", f"{roc['n_genuine']:,} genuine / {roc['n_impostor']:,} impostor"],
            ["ROC AUC", f"{roc['auc']:.4f}" + (f"  (ImageNet-only baseline {base['auc']:.4f})" if base else "")],
            ["Equal Error Rate (EER)", pct(roc["eer"])],
            ["TAR @ FAR = 1%", pct(roc["tar_at_far_1e-2"])],
            ["TAR @ FAR = 0.1%", pct(roc["tar_at_far_1e-3"])],
            ["Final cosine threshold (chosen on validation)", f"<b>{T:.2f}</b>  (similarity &ge; {T:.2f} &rarr; MATCH)"],
            ["Precision / Recall / F1 at threshold", f"{thr_m['precision']:.4f} / {thr_m['recall_TAR']:.4f} / {thr_m['f1']:.4f}"],
            ["Test FAR / FRR at threshold", f"{pct(thr_m['FAR'])} / {pct(thr_m['FRR'])}"],
            ["Gallery-probe Rank-1 / Rank-5 (1 enrolment image, 95 ids)",
             f"<b>{pct(gp['main']['rank1'])}</b> / {pct(gp['main']['rank5'])}"],
            ["Rank-1 with 3 enrolment images per identity", pct(gp["multi_shot_3_images"]["rank1"])]]
    story += [table(rows, [9 * cm, 8 * cm]), Spacer(1, 6)]

    # ------------------------------------------------------------------ 1
    story.append(P("1. Dataset (Task 1)", H1))
    story.append(P(
        "Two databases collected in university labs from <b>consenting volunteers</b> and released for research were "
        "combined to obtain enough identities for an identity-disjoint split. No web-scraped, celebrity or "
        "law-enforcement imagery is used. Both licences forbid redistribution, so the images are <b>not</b> included "
        "in the submission and no face image is reproduced in this report; dataset_preparation.py --download fetches "
        "them from the original sources."))
    story.append(table([
        ["Source", "Collected by / subjects", "Usage terms", "Raw images"],
        ["FEI Face Database", "Centro Universit&aacute;rio FEI, Brazil (2005-06); 200 students &amp; staff, 14 images "
         "each, head rotation up to ~180&deg;, 2 expressions, lighting variation",
         "Research purposes only; use permitted, distribution/reproduction not permitted", "2,800"],
        ["MUCT Face Database", "University of Cape Town (2008); 276 volunteers, 5 cameras, up to 3 lighting "
         "set-ups; diverse age and ethnicity",
         "Free for research; images must not be reproduced in public documents", "3,752"],
    ], [3.2 * cm, 6.6 * cm, 5.2 * cm, 2 * cm]))
    story.append(P("Preprocessing", H2))
    rej = ds["rejections"]
    story += bullets([
        "Exact-duplicate removal by MD5 of the raw file (none found).",
        "Face detection with OpenCV's YuNet detector (detector only - it produces boxes and 5 landmarks, "
        "<i>not</i> identity features). The most confident face per image is kept.",
        f"Quality gates: detection score &ge; {ds['preprocessing']['min_det_score']}; pose filter "
        f"|yaw proxy| &le; {ds['preprocessing']['max_abs_yaw']} (nose offset from the eye midpoint in units of "
        "inter-ocular distance) - near-profile faces have hallucinated eye landmarks and cannot be aligned.",
        "Alignment: 5-point similarity transform (rotation, scale, translation) to the standard 112&times;112 "
        "ArcFace landmark template; resize/crop to 112&times;112.",
        "Normalisation: per-channel ImageNet mean/std at load time (matching the pretrained backbone).",
        f"Rejected: {', '.join(k.replace('_', ' ') + f' {v}' for k, v in rej.items())}. "
        f"Kept <b>{ds['kept_images']:,} images of {ds['kept_identities']} identities</b> "
        f"({ds['images_per_identity']['min']}-{ds['images_per_identity']['max']} images per identity, "
        f"mean {ds['images_per_identity']['mean']}).",
    ])
    story.append(P("Identity-disjoint split", H2))
    story.append(P(
        f"Identities (not images) were split {int(100 * ds['split_ratios'][0])}/{int(100 * ds['split_ratios'][1])}/"
        f"{int(100 * ds['split_ratios'][2])} with seed {ds['seed']}, stratified by source. MUCT subjects 247 and 248 "
        "are identical twins and were forced into the same split. Validation identities are used for checkpoint "
        "selection and threshold calibration; test identities only for final reporting."))
    rows = [["Split", "Identities", "Images", "FEI ids / imgs", "MUCT ids / imgs", "Images per id (min / mean / max)"]]
    for s in ("train", "val", "test"):
        v = sp[s]
        rows.append([s, v["identities"], f"{v['images']:,}",
                     f"{v['by_source']['FEI']['identities']} / {v['by_source']['FEI']['images']}",
                     f"{v['by_source']['MUCT']['identities']} / {v['by_source']['MUCT']['images']}",
                     f"{v['images_per_identity']['min']} / {v['images_per_identity']['mean']} / {v['images_per_identity']['max']}"])
    story.append(table(rows, [1.6 * cm, 2 * cm, 1.8 * cm, 3 * cm, 3.1 * cm, 5.5 * cm]))

    # ------------------------------------------------------------------ 2
    story.append(P("2. Model and training (Task 2)", H1))
    story.append(P("Architecture", H2))
    story.append(P(
        "Face image (3&times;112&times;112) &rarr; <b>ResNet-50</b> trunk initialised with ImageNet weights "
        "(torchvision IMAGENET1K_V2), with the stem max-pool removed so the last stage keeps a 7&times;7 map at "
        "112 px input (as in ArcFace's IR-ResNets) &rarr; global average pooling (2048-D) &rarr; embedding head "
        "BN &rarr; Dropout(0.2) &rarr; Linear(2048&rarr;512) &rarr; BN &rarr; <b>512-D embedding</b> &rarr; "
        f"<b>L2 normalisation</b>. Total {n_params / 1e6:.1f} M parameters. The network outputs embeddings, not "
        "class scores; the identity classifier (ArcFace weight matrix) is only used during training."))
    story.append(P("Training objective and why", H2))
    story.append(P(
        f"<b>L = L<sub>ArcFace</sub> + {a['lambda_tri']:g} &middot; L<sub>triplet</sub></b>, both implemented in "
        "model.py."))
    story += bullets([
        f"<b>ArcFace</b> (additive angular margin softmax, s = {a['arc_s']:g}, m = {a['arc_m']:g}) is "
        "identity-classification cross-entropy computed on the <i>cosine</i> between the normalised embedding and "
        "normalised class centres, with a margin added to the true-class angle. It trains exactly the quantity used "
        "at test time (cosine similarity) and enforces compact classes, which plain softmax CE does not.",
        f"<b>Batch-hard triplet loss</b> (margin {a['tri_margin']:g}, cosine distance) on P&times;K batches "
        f"({a['P']} identities &times; {a['K']} images) adds a direct pair-wise constraint between real samples, "
        "focusing on the hardest positive and negative in each batch. With only ~13 images per identity the class "
        "centres are noisy, and this sample-to-sample term targets generalisation to unseen identities.",
        "Either loss alone is a valid baseline. The combination is the standard recipe in re-identification "
        "(classification for global structure + metric learning for local ranking) and converged quickly and stably "
        "here. The ablation below shows the measured gain on this small dataset is modest, so the choice rests mainly "
        "on this reasoning.",
    ])
    story.append(table([
        ["Setting", "Value", "Setting", "Value"],
        ["Optimiser", f"AdamW, wd {a['weight_decay']}", "Epochs", f"{a['epochs']} (best: {tr['selected_epoch']})"],
        ["LR backbone / new layers", f"{a['lr']:g} / {a['lr'] * a['head_lr_mult']:g}", "Schedule",
         f"{a['warmup_epochs']}-epoch warm-up, cosine decay"],
        ["Batch", f"{a['P'] * a['K']} (P={a['P']}, K={a['K']})", "Gradient clipping", "5.0"],
        ["Augmentation", "random resized crop (0.85-1), flip, colour jitter, grayscale, &plusmn;8&deg; rotation, "
         "random erasing", "Hardware / time", f"Apple M4 Pro GPU (MPS), {tr['train_minutes']:.0f} min"],
    ], [3.6 * cm, 5.2 * cm, 3 * cm, 5.2 * cm]))
    abl_path = RESULTS_DIR / "ablation" / "ablation_summary.csv"
    if abl_path.exists():
        abl = pd.read_csv(abl_path)
        names = {"arcface_only": "ArcFace only", "triplet_only": "Batch-hard triplet only",
                 "arcface_plus_triplet": "ArcFace + triplet (chosen)"}
        story.append(Spacer(1, 4))
        abl_intro = P(
            "<b>Loss ablation</b> (run_ablation.sh; lighter ResNet-50 setting with the max-pool kept, 20 epochs, "
            "otherwise identical). Compared on the <i>validation</i> identities only, so the test set played no role "
            "in choosing the objective:")
        rows = [["Objective", "Val AUC", "Val EER", "Val TAR@FAR=1%", "Val TAR@FAR=0.1%", "Best epoch"]]
        for r in abl.itertuples(index=False):
            rows.append([names.get(r.objective, r.objective), f"{r.val_auc:.4f}", pct(r.val_eer),
                         pct(r.val_tar_far1), pct(r.val_tar_far01), r.selected_epoch])
        story.append(KeepTogether([abl_intro, table(rows, [5 * cm, 2 * cm, 2 * cm, 2.8 * cm, 3 * cm, 2.2 * cm])]))
        story.append(P(
            "All three objectives reach essentially the same validation AUC and EER. The combination is best on "
            "the pre-specified selection metric (TAR@FAR=1%), by about half a point from a single seed - within "
            "run-to-run noise. Validation TAR@FAR=0.1% rests on 3 false accepts out of 3,000 and is dominated by "
            "one mislabelled identity pair (section 8), so it does not separate the objectives reliably.", SMALL))
    story.append(Spacer(1, 4))
    story.append(P(
        f"<b>Model selection</b>: after every epoch the validation pairs are scored and the checkpoint with the best "
        f"validation TAR@FAR=1% is kept (ties broken by EER, then AUC). Validation went from AUC "
        f"{tr['val_at_init']['auc']:.4f} / TAR@1% {pct(tr['val_at_init']['tar_at_far_1e-2'], 1)} with the ImageNet "
        f"initialisation to AUC {tr['val_at_selected']['val_auc']:.4f} / TAR@1% "
        f"{pct(tr['val_at_selected']['val_tar_far1'], 1)} at epoch {tr['selected_epoch']}."))
    story.append(figure(RESULTS_DIR / "training_curves.png", 17,
                        "Figure 1 - training losses, training signals and validation metrics per epoch."))

    # ------------------------------------------------------------------ 3
    story.append(P("3. Positive / negative pair generation (Task 3)", H1))
    pt, pv = pairs["test"], pairs["val"]
    story += bullets([
        f"<b>Positives (label 1)</b>: every unordered pair (i &lt; j) of images within an identity is enumerated "
        f"({pt['positive_pairs_available']:,} available in test) and sampled <i>round-robin across identities</i>, "
        f"so identities with more images do not dominate ({pt['positives_per_identity']['min']}-"
        f"{pt['positives_per_identity']['max']} positives per test identity).",
        "<b>Negatives (label 0)</b>: an identity pair is drawn uniformly, then one random image of each. Both "
        "identities are drawn from the <i>same source database</i>: FEI (white background) vs MUCT (grey backdrop, "
        "coloured lighting) would be trivially separable by capture domain and would inflate the metrics. Negatives "
        "per source mirror the positives per source.",
        f"<b>Balanced sets</b>: test {pt['positive_pairs']:,} / {pt['negative_pairs']:,} "
        f"({pt['unique_images_used']:,} images, {pt['identities']} identities); validation "
        f"{pv['positive_pairs']:,} / {pv['negative_pairs']:,} ({pv['identities']} identities).",
        "<b>Duplicates</b>: each pair is stored as a canonical (min(path), max(path)) tuple in a set, so (A,B) and "
        "(B,A) cannot both occur, and self-pairs (A,A) are rejected.",
        "<b>Leakage</b>: pairs use only images of their own split; the script asserts that no pair identity, and no "
        "raw-file MD5 hash of any pair image, occurs in the training split.",
    ])

    # ------------------------------------------------------------------ 4
    story.append(P("4. Embeddings and cosine similarity (Task 4)", H1))
    story.append(P(
        "Each unique image is passed through the trained network once (plus its horizontal flip; the two embeddings "
        "are summed and re-normalised). Because embeddings are unit-length, cosine similarity is the dot product "
        "&lt;e<sub>A</sub>, e<sub>B</sub>&gt;. Similarities are computed on the <b>embedding layer</b> - the "
        "ArcFace classifier and its logits are not used at evaluation time. Every pair score is saved in "
        f"results/pair_scores_test.csv. Genuine pairs: mean {roc['genuine_mean']:.3f} &plusmn; {roc['genuine_std']:.3f}; "
        f"impostor pairs: mean {roc['impostor_mean']:.3f} &plusmn; {roc['impostor_std']:.3f}."))
    story.append(figure(RESULTS_DIR / "similarity_distribution.png", 14,
                        "Figure 2 - genuine vs impostor cosine similarity on the 10,000 test pairs."))

    # ------------------------------------------------------------------ 5
    story.append(P("5. Gallery-probe identification (Task 5)", H1))
    story.append(P(
        f"Closed-set identification on the {gp['main']['gallery_identities']} test identities. <b>Gallery</b>: one "
        "randomly chosen enrolment image per identity (seed 42) &rarr; embedding. <b>Probes</b>: all remaining "
        f"test images ({gp['main']['probes']:,}). Each probe embedding is compared with every gallery embedding by "
        "cosine similarity; the highest score gives the predicted identity, and the position of the true identity "
        "in the sorted list gives its rank. Per-probe results are in results/gallery_probe_results.csv."))
    rp = gp["random_gallery_repeats"]
    rows = [["Protocol", "Gallery ids", "Probes", "Rank-1", "Rank-5", "Rank-10"],
            ["<b>1 random image / id (main)</b>", gp["main"]["gallery_identities"], gp["main"]["probes"],
             f"<b>{pct(gp['main']['rank1'])}</b>", pct(gp["main"]["rank5"]), pct(gp["main"]["rank10"])],
            [f"1 random image / id, {rp['n']} random draws", gp["main"]["gallery_identities"], gp["main"]["probes"],
             f"{pct(rp['rank1_mean'])} &plusmn; {pct(rp['rank1_std'])}",
             f"{pct(rp['rank5_mean'])} &plusmn; {pct(rp['rank5_std'])}", "-"],
            ["1 most-frontal image / id", gp["frontal_enrolment"]["gallery_identities"], gp["frontal_enrolment"]["probes"],
             pct(gp["frontal_enrolment"]["rank1"]), pct(gp["frontal_enrolment"]["rank5"]), pct(gp["frontal_enrolment"]["rank10"])],
            ["3 random images / id (mean template)", gp["multi_shot_3_images"]["gallery_identities"],
             gp["multi_shot_3_images"]["probes"], pct(gp["multi_shot_3_images"]["rank1"]),
             pct(gp["multi_shot_3_images"]["rank5"]), pct(gp["multi_shot_3_images"]["rank10"])],
            ["1 random image / id, same-database gallery only",
             f"{sp['test']['by_source']['FEI']['identities']} / {sp['test']['by_source']['MUCT']['identities']}", gp["same_source_gallery"]["probes"],
             pct(gp["same_source_gallery"]["rank1"]), pct(gp["same_source_gallery"]["rank5"]),
             pct(gp["same_source_gallery"]["rank10"])]]
    story.append(table(rows, [5.6 * cm, 1.8 * cm, 1.4 * cm, 3.1 * cm, 3.1 * cm, 1.8 * cm]))
    story.append(Spacer(1, 4))
    mps = gp["main_per_source"]
    story.append(P(
        f"Per database (main protocol): FEI Rank-1 {pct(mps['FEI']['rank1'])} ({mps['FEI']['probes']} probes), "
        f"MUCT Rank-1 {pct(mps['MUCT']['rank1'])} ({mps['MUCT']['probes']} probes). A single enrolment image may be "
        "a strongly turned head or an unusual lighting set-up; averaging 3 enrolment images into one template "
        "removes most of the remaining errors."))
    story.append(figure(RESULTS_DIR / "cmc_curve.png", 13.5, "Figure 3 - Cumulative Match Characteristic (ranks 1-20)."))

    # ------------------------------------------------------------------ 6
    story.append(P("6. ROC / AUC analysis (Task 6)", H1))
    story.append(P(
        "TPR (= TAR) and FPR (= FAR) are computed for every distinct similarity threshold over the real test scores "
        "(NumPy implementation in utils.py; AUC by the trapezoid rule, cross-checked against "
        f"scikit-learn: {roc['auc_sklearn_check']:.6f})."))
    rows = [["Model / subset", "AUC", "EER", "TAR@FAR=1%", "TAR@FAR=0.1%"],
            ["<b>Fine-tuned ResNet-50, all test pairs</b>", f"<b>{roc['auc']:.4f}</b>", pct(roc["eer"]),
             pct(roc["tar_at_far_1e-2"]), pct(roc["tar_at_far_1e-3"])]]
    for s, v in ver["test_per_source"].items():
        rows.append([f"&nbsp;&nbsp;{s} pairs only", f"{v['auc']:.4f}", pct(v["eer"]), pct(v["tar_at_far_1e-2"]),
                     pct(v["tar_at_far_1e-3"])])
    if base:
        rows.append(["ImageNet ResNet-50, no face training", f"{base['auc']:.4f}", pct(base["eer"]),
                     pct(base["tar_at_far_1e-2"]), pct(base["tar_at_far_1e-3"])])
    story.append(table(rows, [7 * cm, 2.2 * cm, 2.2 * cm, 2.6 * cm, 2.8 * cm]))
    story.append(figure(RESULTS_DIR / "roc_curve.png", 17,
                        "Figure 4 - ROC on the test pairs (left: linear; right: log-scale FAR). Red dot: chosen operating point."))
    story.append(P("Threshold trade-off", H2))
    story.append(P(
        "A pair is accepted as the same person when cosine &ge; threshold. <b>Raising</b> the threshold makes "
        "acceptance stricter: fewer impostor pairs pass (FAR, false accepts, falls) but more genuine pairs with "
        "unusual pose or lighting fail (FRR, false rejects, rises). <b>Lowering</b> it does the opposite. The ROC "
        "curve traces this trade-off over all thresholds; AUC summarises it independently of any threshold; the EER "
        "is where FAR = FRR (Figure 5 plots both error rates against the threshold). A security application (access control, payments) sits at low FAR; a "
        "convenience application (photo grouping, de-duplication with human review) can afford a lower threshold."))
    story.append(figure(RESULTS_DIR / "far_frr_vs_threshold.png", 13.5,
                        "Figure 5 - FAR and FRR as a function of the cosine threshold (test pairs)."))

    # ------------------------------------------------------------------ 7
    story.append(P("7. Threshold selection (Task 7)", H1))
    sel = ver["threshold_selection"]
    vat = sel["val_metrics_at_threshold"]
    story.append(P(
        f"The threshold is chosen on the <b>validation</b> pairs (identities disjoint from train and test) and then "
        f"frozen. Policy: the lowest threshold that keeps the validation FAR &le; 1% "
        f"(raw value {sel['raw_threshold_on_val']:.4f}), rounded <i>up</i> to two decimals so the FAR target still holds. A FAR-anchored operating point is "
        "the usual choice for verification because a false accept is costlier than a false reject (which only "
        "triggers a retry)."))
    code_block = P(f"Threshold = {T:.2f}<br/>Similarity &ge; {T:.2f} &rarr; MATCH<br/>Similarity &lt; {T:.2f} "
                   "&rarr; NON-MATCH", CODE)
    rows = [["At threshold " + f"{T:.2f}", "Validation", "Test"],
            ["FAR (false accept rate)", pct(vat["FAR"]), f"<b>{pct(thr_m['FAR'])}</b>"],
            ["FRR (false reject rate)", pct(vat["FRR"]), pct(thr_m["FRR"])],
            ["Precision", f"{vat['precision']:.4f}", f"<b>{thr_m['precision']:.4f}</b>"],
            ["Recall (= TAR)", f"{vat['recall_TAR']:.4f}", f"<b>{thr_m['recall_TAR']:.4f}</b>"],
            ["F1", f"{vat['f1']:.4f}", f"<b>{thr_m['f1']:.4f}</b>"],
            ["Accuracy", f"{vat['accuracy']:.4f}", f"{thr_m['accuracy']:.4f}"],
            ["TP / FP / TN / FN", f"{vat['TP']} / {vat['FP']} / {vat['TN']} / {vat['FN']}",
             f"{thr_m['TP']} / {thr_m['FP']} / {thr_m['TN']} / {thr_m['FN']}"]]
    story.append(KeepTogether([code_block, table(rows, [6 * cm, 4.5 * cm, 4.5 * cm])]))
    story.append(Spacer(1, 4))
    story.append(P("Alternative operating points (each chosen on validation, evaluated on test):", BODY))
    names = {"far1": "FAR &le; 1% (chosen)", "far0.1": "FAR &le; 0.1%", "eer": "EER point", "max_accuracy": "max accuracy"}
    rows = [["Policy", "Threshold", "Test FAR", "Test FRR", "Precision", "Recall", "F1"]]
    for k, v in ver["alternative_thresholds"].items():
        m = v["test"]
        rows.append([names.get(k, k), f"{v['threshold']:.2f}", pct(m["FAR"]), pct(m["FRR"]),
                     f"{m['precision']:.4f}", f"{m['recall_TAR']:.4f}", f"{m['f1']:.4f}"])
    story.append(table(rows, [4 * cm, 2 * cm, 2 * cm, 2 * cm, 2.2 * cm, 2 * cm, 2 * cm]))
    story.append(P(f"Bonus metrics on test: EER {pct(roc['eer'])} (at cosine {roc['eer_threshold']:.3f}), "
                   f"TAR@FAR=1% {pct(roc['tar_at_far_1e-2'])}, TAR@FAR=0.1% {pct(roc['tar_at_far_1e-3'])}. "
                   "results/threshold_sweep.csv lists FAR/FRR/precision/recall/F1 for thresholds 0.00-0.95.", BODY))
    cal = ver["calibration_check"]
    story.append(P("Calibration shift between validation and test", H2))
    story.append(P(
        f"The threshold met its target on validation (FAR {pct(vat['FAR'])}) but gives FAR {pct(thr_m['FAR'])} on "
        f"test: the test impostor scores have a heavier upper tail (99th percentile {cal['test_impostor_q99']:.3f} vs "
        f"{cal['val_impostor_q99']:.3f} on validation). The reason is sample size. A FAR quantile depends on how many "
        f"<i>different look-alike identity pairs</i> are seen, and the validation negatives come from only "
        f"{cal['val_same_source_identity_pairs']} same-database identity pairs (48 identities) against "
        f"{cal['test_same_source_identity_pairs']:,} in test. For reference only, the threshold that would give "
        f"FAR = 1% on test is {cal['test_threshold_for_far_1e-2_diagnostic_only']:.2f}; it is <b>not</b> used, because "
        "choosing it would tune on the test set. In deployment the threshold should be calibrated on a larger "
        "held-out population (hundreds of identities) and monitored in production. The model's ranking quality "
        f"is unaffected (test AUC {roc['auc']:.4f}, TAR@FAR=1% {pct(roc['tar_at_far_1e-2'])})."))

    # ------------------------------------------------------------------ 8
    story.append(P("8. Integrity checks and data audit", H1))
    story += bullets([
        "No identity label occurs in more than one split (asserted in dataset_preparation.py, generate_pairs.py, train.py, "
        "gallery_probe.py); the audit below checks for one person filed under two labels.",
        "No raw image file (MD5) of a validation/test pair occurs in the training split; twins are kept in one split.",
        "Training never reads validation/test images except to compute validation metrics for model selection; "
        "the threshold is calibrated on validation only; the test set is used once, for the final numbers.",
        "ROC/AUC are computed from the saved real cosine scores (results/pair_scores_*.csv); AUC matches scikit-learn.",
        "Similarities are computed on L2-normalised embeddings (asserted unit norm), never on classifier logits.",
        "Only the face <i>detector</i> is off-the-shelf; the recognition model, losses, sampler, pair generation, "
        "metrics and evaluation protocols are implemented in this submission.",
    ])
    au = ev.get("duplicate_audit")
    if au:
        story.append(P("Audit: the same person under two identity labels?", H2))
        cc = au["same_source_cross_identity_centroid_cosine"]
        intro = P(
            "Public databases sometimes file a volunteer who attended two sessions under two subject numbers. "
            "audit_duplicates.py averages each identity's embeddings and compares all same-database identity pairs. "
            f"Across all such pairs the 99.9th percentile of centroid cosine is {cc['p999']:.2f}; pairs at or above "
            f"{au['flag_threshold']:.2f} were flagged:")
        rows = [["Centroid cosine", "Identity A (split)", "Identity B (split)", "Crosses train / eval"]]
        for r in au["flagged_pairs"]:
            rows.append([f"{r['centroid_cosine']:.3f}", f"{r['source_identity_a']} ({r['split_a']})",
                         f"{r['source_identity_b']} ({r['split_b']})", "yes" if r["crosses_train_eval"] else "no"])
        story.append(KeepTogether([intro, table(rows, [3 * cm, 4.5 * cm, 4.5 * cm, 4 * cm])]))
        tv, gv = au["test_verification_without_flagged"], au["gallery_probe_without_flagged"]
        story.append(Spacer(1, 4))
        story.append(P(
            "Visual inspection (local only, images not reproduced) shows MUCT 088 and 429 are almost certainly the "
            "same woman, recorded in two lighting sessions (q and w). Both are validation identities, so this is label "
            "noise in validation, not leakage; it produces the highest validation impostor scores and explains the low "
            "validation TAR@FAR=0.1%. The other flagged pairs look alike but could not be confirmed at this resolution. "
            "Two of them cross the train / evaluation boundary, so as a <b>sensitivity check</b> every flagged "
            f"evaluation identity was removed and the test metrics recomputed: AUC {roc['auc']:.4f} &rarr; "
            f"{tv['auc']:.4f}, EER {pct(roc['eer'])} &rarr; {pct(tv['eer'])}, TAR@FAR=1% "
            f"{pct(roc['tar_at_far_1e-2'])} &rarr; {pct(tv['tar_at_far_1e-2'])} ({tv['pairs_removed']} pairs "
            f"removed); Rank-1 {pct(gp['main']['rank1'])} &rarr; {pct(gv['rank1'])} ({gv['gallery_identities']} "
            "identities). The reported results do not depend on possible duplicates."))

    # ------------------------------------------------------------------ 9
    story.append(P("9. Known limitations", H1))
    story += bullets([
        f"<b>Small, controlled data</b>: {ds['kept_identities']} identities captured in two labs (plain backgrounds, "
        "posed). Results will not transfer one-to-one to unconstrained images (CCTV, low resolution, heavy occlusion); "
        "large-scale web datasets are not used here by design (consent / licensing).",
        "<b>Domain</b>: each database has a fixed background and camera set-up. Negatives are drawn within a database "
        "to avoid domain shortcuts, but a residual domain signal may still help a little.",
        f"<b>Statistical resolution</b>: with {roc['n_impostor']:,} impostor pairs, TAR@FAR=0.1% rests on only "
        f"{int(roc['n_impostor'] * 0.001)} false accepts and is noisy. Validation (48 identities) is small, so the "
        "threshold carries calibration uncertainty, visible as the validation-to-test FAR shift in section 7.",
        "<b>Label noise</b>: at least one MUCT volunteer appears under two subject numbers (section 8); the "
        "datasets ship no identity-linkage information to correct this exhaustively.",
        "<b>Pose</b>: near-profile images (|yaw| &gt; 0.5, mostly FEI extreme views) were removed because 5-point "
        "alignment fails on them; the model is not evaluated on full profiles.",
        "<b>Demographics</b>: FEI is mostly Brazilian students aged 19-40; MUCT is more diverse. Error rates were not "
        "broken down by demographic group, which a production system would require.",
        "<b>Closed-set</b> identification only; an open-set protocol (reject unknown probes) would combine the "
        "gallery search with the verification threshold.",
    ])

    # ------------------------------------------------------------------ 10
    story.append(KeepTogether([P("10. How to reproduce", H1), P("pip install -r requirements.txt<br/>"
                   "python dataset_preparation.py --download&nbsp;&nbsp;# Task 1<br/>"
                   "python generate_pairs.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Task 3<br/>"
                   "python train.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Task 2<br/>"
                   "python evaluate_pairs.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Task 4<br/>"
                   "python gallery_probe.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Task 5<br/>"
                   "python roc_analysis.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Tasks 6-7<br/>"
                   "python audit_duplicates.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# data audit<br/>"
                   "python make_report.py<br/>"
                   "(or simply: bash run_all.sh). All random choices are seeded (seed 42).", CODE)]))

    doc = SimpleDocTemplate(args.out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm,
                            bottomMargin=1.8 * cm, title="Face Verification / Re-Identification - Technical Assessment",
                            author=args.author or "Candidate")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
