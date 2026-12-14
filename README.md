# EEG Spectral Analysis: Pre vs Post Yoga in MCI / Mild Dementia

A Python pipeline for resting-state EEG analysis, developed in collaboration with **AIIMS Bhubaneswar**. It compares brain activity before and after a yoga intervention in patients with Mild Cognitive Impairment (MCI) or mild dementia.


## Background

EEG records the brain's electrical activity as a mix of frequency bands:

| Band | Range | Why it matters |
|---|---|---|
| Delta | 0.5-4 Hz | Increases with slowing of brain activity |
| Theta | 4-8 Hz | Increases in drowsiness and cognitive decline |
| Alpha | 8-13 Hz | Linked to a relaxed, alert brain |
| Beta | 13-30 Hz | Linked to active thinking |

The goal is to measure how these bands change between the pre-yoga and post-yoga recordings of each patient.

## What the pipeline does

1. **Load** EDF recordings using MNE
2. **Clean channel names** (e.g. `EEG O1-REF` becomes `O1`) and keep only EEG channels, dropping ECG, EMG and other signals
3. **Resample** everything to 256 Hz
4. **Filter**: 1 Hz high-pass, 45 Hz low-pass, 50 Hz notch
5. **Skip the first 30 seconds** of each recording
6. **Build a personal alert-alpha baseline** for each patient from their first clean segments
7. **Cut into 4-second epochs**
8. **Reject bad epochs** using 8 ordered rules:
   - Large amplitude (movement, blinks)
   - Flat signal
   - Posterior theta dominance
   - Frontal theta/alpha ratio
   - Alpha absence (Hori stage)
   - Alpha dropout from the patient's own baseline
   - Microsleep (continuous theta dominance)
   - Muscle artifact (high gamma)
9. **Select 30 clean epochs** per recording (flag if fewer than 30, exclude if fewer than 20)
10. **Spectral analysis** with a Hanning-window FFT
11. **Export** result tables, a rejection log, patient summaries and comparison charts

## Parameters computed (16)

- Absolute power: delta, theta, alpha, beta
- Relative power: delta, theta, alpha (global, posterior, frontal)
- Ratios: theta/alpha (global, posterior, frontal), delta/alpha (global)
- Peak alpha frequency (global, posterior)
- Spectral edge frequency (SEF95)

Regions: posterior (O1, O2, P3, P4), frontal (F3, F4, Fz).

## Visual outputs

- Pre vs post bar chart for all parameters
- Radar chart of band power profile
- Percentage change chart
- Colour-coded summary table

## Tech stack

Python, MNE-Python, NumPy, SciPy, pandas, Matplotlib, Seaborn, Google Colab

## How to run

1. Open `eeg_pipeline.ipynb` in Google Colab
2. Install dependencies: `pip install -r requirements.txt`
3. Upload your own `*_pre.edf` and `*_post.edf` files when prompted
4. Run the cells in order
5. Download `results_table.xlsx`, `rejection_log.xlsx` and the charts

## Challenges solved

- **Different recording setups:** pre and post files had different sampling rates (125 Hz and 256 Hz) and channel naming, so I standardised both
- **Non-EEG channels:** one file had 103 channels including ECG, EMG and trigger signals that distorted the amplitude check, so I filtered to EEG channels only
- **All epochs rejected on first run:** I diagnosed the cause (channel mismatch and amplitude check on non-EEG channels) and fixed it
- **Amplitude threshold:** I tested several thresholds against the data before choosing one

## Data privacy

This repository contains **no patient data**. EDF recordings and result tables are excluded through `.gitignore`. The pipeline is shared as code only.

## Limitations and future work

- Currently validated on [one patient / 30 patients]; the batch version runs all patients together
- Statistical testing (paired t-test or Wilcoxon signed-rank) across the full group
- Artifact removal using ICA
- Multiple-comparison correction for the 16 parameters

## Web app (Streamlit)

A browser app that runs the same pipeline on one patient at a time.

**Features**
- Upload a pre-yoga and a post-yoga EDF file
- Automatic QC panel (channels used, clean vs rejected epochs, status)
- 16-parameter pre vs post comparison table
- Graphs: power spectrum, relative band power, % change, rejections by rule
- Auto-generated patient summary
- Download results as Excel and the summary as text

**Run locally**
```
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501, upload the two EDF files and click **Run analysis**.

**Settings (sidebar):** amplitude threshold, target epoch count, optional average reference, random seed.

**Note:** the app is intended for local or private use. Do not upload identifiable patient data to a public server.

## Acknowledgement

Developed under the guidance of Dr. Manya, AIIMS Bhubaneswar.

## Author

**Kilari Siva Prasad**
B.Tech ECE, MANIT Bhopal
sivaprasadkilari333@gmail.com
