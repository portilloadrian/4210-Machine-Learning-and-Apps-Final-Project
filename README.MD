# Audio Graph Reader

Audio Graph Reader is a STEM accessibility prototype that turns graph position into playback time and graph values into pitch. It can play timed alerts for sharp drops, spikes, slope changes, and flatlines. The project tests how many useful cues a detector can deliver while keeping false alerts low.

## Run locally

This project was tested with Python 3.13, NumPy, scikit-learn, and PyTorch. From this project folder, install the [pinned dependencies](requirements-recurrent.txt) and generate the demo with the included checkpoints.

```sh
python -m pip install -r requirements-recurrent.txt
python sonification.py --reliable --duration 10
```

Open `demo_reliable/index.html` in a browser. Choose an example and switch among **Plain graph**, **Original alerts**, and **Calibrated alerts**. The dashed line marks the known event and triangles mark the alerts in the selected track. Run `python verify_pipeline.py` to check the data generator and scorer.

## Model and training

The final hybrid uses derivative rules for sharp drops and spikes and a **bidirectional GRU** for slope changes and flatlines. The GRU has 32 hidden units per direction. It reads x, y, their per-step changes, and 18 short- and long-window features that summarize evidence for sustained changes. It trained on 700 synthetic event graphs and 350 no-event graphs for 12 epochs using Adam and class-weighted cross-entropy. Epoch 11 had the lowest validation loss. Validation data set the per-class alert thresholds.

| Task | Main code |
| --- | --- |
| Training | [all_events.py](audio_graph_reader/all_events.py) trains the final GRU. [recurrent.py](audio_graph_reader/recurrent.py) defines the network and training loop. |
| Inference | [all_events.py](audio_graph_reader/all_events.py) combines rule and GRU scores. [benchmark.py](audio_graph_reader/benchmark.py) turns peaks into alerts, and [alert_reliability.py](audio_graph_reader/alert_reliability.py) calibrates the thresholds. |
| Demo | [sonification.py](sonification.py) generates the WAVs and browser demo. |

To retrain and recalibrate the final model using the included reference checkpoint:

```sh
python -m audio_graph_reader.all_events
python -m audio_graph_reader.alert_reliability
```

## Best results and limitations

On an independent audit of 300 event graphs and 300 no-event graphs, the calibrated hybrid achieved **75.7% precision, 69.7% recall, 0.726 overall F1, and 0.715 macro F1**. An alert had to name the right event and fall within three sample steps of its onset. Calibration cut false alerts from **99 to 67**. Correct detections went from **218 to 209**.

|     Event    | Correct detections |   F1  |
| ------------ | ------------------ | ----- |
|  Sharp drop  |        69/71       | 0.979 |
|    Spike     |        68/70       | 0.986 |
| Slope change |        17/70       | 0.309 |
|   Flatline   |        55/89       | 0.588 |

Slope changes remain the weakest class. Flatlines also produced 43 false alerts. The benchmark uses synthetic graphs with at most one injected event, and bidirectional inference requires the full graph before playback.

[Full audit results](results/alert_reliability.json) · [All-event benchmark](results/all_event_results.json)

## Project milestones

1. Built the synthetic generator, event scorer, and pitch-based demo.
2. Compared derivative rules and logistic regression with a vanilla RNN and GRU, then added change-point features and no-event training.
3. Added longer x windows, combined the GRU with derivative rules, and calibrated the alert thresholds for playback.
4. Tested matched slope pairs. The best candidate reached 26.4% slope recall on its final audit and produced more false alerts, so the calibrated hybrid was selected for the demo.

[Earlier experiment results](results/experiments/)

## References and inspiration

- **Accessibility motivation.** Takashi Hasuo’s article describes the barriers screen reader users face when learning data science through visual graphs. It motivated the project’s focus on listening to changes in a graph. [Finding ways to learn data science without relying on sight](https://takashi-hasuo.medium.com/what-would-it-take-to-learn-data-science-without-relying-on-sight-4799524d2108)
- **Graph sonification.** Hasuo’s project and `audio-plot-lib` demonstrate using pitch to represent graph values and playing a curve as audio. Audio Graph Reader applies that idea by mapping x to playback time and y to pitch, using NumPy and Python’s `wave` module to render the audio. [Screen reader resources](https://hassaku.github.io/DS-and-ML-with-screen-reader/) · [audio-plot-lib](https://github.com/hassaku/audio-plot-lib)
- **Prediction-driven cues.** Google Research’s Project Guideline uses model predictions to trigger audio feedback for runners. That design inspired the timed alerts placed at graph events predicted by this project’s rule-based and GRU detector. [Project Guideline](https://research.google/blog/project-guideline-enabling-those-with-low-vision-to-run-independently/)
