# MindGuide AI — Error Analysis Report

Total misclassified: 87

## Error Category Distribution

- **noisy_label**: 56 (64.4%)

- **short_vague_input**: 31 (35.6%)


---

## Detailed Failure Cases


### Case #1
| Field | Value |
|---|---|
| **ID** | 764 |
| **Journal Text** | *"still heavy"* |
| **Metadata** | sleep=4.0h, stress=3, energy=5, time=afternoon, ambience=mountain |
| **True Label** | emotional_state=`focused`, intensity=`2` |
| **Predicted** | emotional_state=`overwhelmed`, intensity=`2` |
| **Confidence** | 0.400 |
| **Error Category** | `short_vague_input` |

**Why Model Failed:** The journal entry is very short (< 5 words): 'still heavy'. There is insufficient text information for the model to make a confident determination. The prediction 'overwhelmed' is essentially a guess driven mainly by metadata, which may not fully capture the nuance of 'focused'.

**Suggested Improvement:** For short-text inputs: (1) give much higher weight to demographic and physiological metadata features, (2) use a separate 'short-text model' trained specifically on minimal-text inputs, (3) always flag these as uncertain and request more detail from the user via a follow-up prompt.

---

### Case #2
| Field | Value |
|---|---|
| **ID** | 740 |
| **Journal Text** | *"honestly got distracted again."* |
| **Metadata** | sleep=8.0h, stress=2, energy=4, time=evening, ambience=forest |
| **True Label** | emotional_state=`overwhelmed`, intensity=`2` |
| **Predicted** | emotional_state=`mixed`, intensity=`1` |
| **Confidence** | 0.273 |
| **Error Category** | `short_vague_input` |

**Why Model Failed:** The journal entry is very short (< 5 words): 'honestly got distracted again.'. There is insufficient text information for the model to make a confident determination. The prediction 'mixed' is essentially a guess driven mainly by metadata, which may not fully capture the nuance of 'overwhelmed'.

**Suggested Improvement:** For short-text inputs: (1) give much higher weight to demographic and physiological metadata features, (2) use a separate 'short-text model' trained specifically on minimal-text inputs, (3) always flag these as uncertain and request more detail from the user via a follow-up prompt.

---

### Case #3
| Field | Value |
|---|---|
| **ID** | 559 |
| **Journal Text** | *"during the session mind was all over the place. later it changed felt better after a bit."* |
| **Metadata** | sleep=8.0h, stress=2, energy=5, time=afternoon, ambience=mountain |
| **True Label** | emotional_state=`calm`, intensity=`5` |
| **Predicted** | emotional_state=`neutral`, intensity=`3` |
| **Confidence** | 0.223 |
| **Error Category** | `noisy_label` |

**Why Model Failed:** This appears to be a labelling inconsistency. The predicted 'neutral' seems plausible given the text and metadata (stress=2.0, energy=5.0). There may be a human annotation error or the true emotional state label reflects temporal complexity (e.g., transitioning between states) that a single label cannot capture. The model is arguably making a reasonable prediction.

**Suggested Improvement:** Implement label smoothing during training to reduce overconfidence on potentially noisy labels. Use inter-annotator agreement metrics to identify consistently mislabelled examples and clean the dataset. Consider multi-label annotation.

---

### Case #4
| Field | Value |
|---|---|
| **ID** | 90 |
| **Journal Text** | *"i couldn't really settle into the cafe track; i kept thinking of everything at once. part of me wants to do everything a..."* |
| **Metadata** | sleep=6.5h, stress=5, energy=2, time=early_morning, ambience=cafe |
| **True Label** | emotional_state=`restless`, intensity=`4` |
| **Predicted** | emotional_state=`overwhelmed`, intensity=`4` |
| **Confidence** | 0.306 |
| **Error Category** | `noisy_label` |

**Why Model Failed:** This appears to be a labelling inconsistency. The predicted 'overwhelmed' seems plausible given the text and metadata (stress=5.0, energy=2.0). There may be a human annotation error or the true emotional state label reflects temporal complexity (e.g., transitioning between states) that a single label cannot capture. The model is arguably making a reasonable prediction.

**Suggested Improvement:** Implement label smoothing during training to reduce overconfidence on potentially noisy labels. Use inter-annotator agreement metrics to identify consistently mislabelled examples and clean the dataset. Consider multi-label annotation.

---

### Case #5
| Field | Value |
|---|---|
| **ID** | 789 |
| **Journal Text** | *"at first kept thinking about work. later it changed still a bit off tbh."* |
| **Metadata** | sleep=4.0h, stress=5, energy=4, time=night, ambience=mountain |
| **True Label** | emotional_state=`focused`, intensity=`1` |
| **Predicted** | emotional_state=`restless`, intensity=`3` |
| **Confidence** | 0.409 |
| **Error Category** | `noisy_label` |

**Why Model Failed:** This appears to be a labelling inconsistency. The predicted 'restless' seems plausible given the text and metadata (stress=5.0, energy=4.0). There may be a human annotation error or the true emotional state label reflects temporal complexity (e.g., transitioning between states) that a single label cannot capture. The model is arguably making a reasonable prediction.

**Suggested Improvement:** Implement label smoothing during training to reduce overconfidence on potentially noisy labels. Use inter-annotator agreement metrics to identify consistently mislabelled examples and clean the dataset. Consider multi-label annotation.

---

### Case #6
| Field | Value |
|---|---|
| **ID** | 515 |
| **Journal Text** | *"at first felt heavy."* |
| **Metadata** | sleep=4.0h, stress=3, energy=3, time=evening, ambience=mountain |
| **True Label** | emotional_state=`mixed`, intensity=`1` |
| **Predicted** | emotional_state=`overwhelmed`, intensity=`2` |
| **Confidence** | 0.475 |
| **Error Category** | `short_vague_input` |

**Why Model Failed:** The journal entry is very short (< 5 words): 'at first felt heavy.'. There is insufficient text information for the model to make a confident determination. The prediction 'overwhelmed' is essentially a guess driven mainly by metadata, which may not fully capture the nuance of 'mixed'.

**Suggested Improvement:** For short-text inputs: (1) give much higher weight to demographic and physiological metadata features, (2) use a separate 'short-text model' trained specifically on minimal-text inputs, (3) always flag these as uncertain and request more detail from the user via a follow-up prompt.

---

### Case #7
| Field | Value |
|---|---|
| **ID** | 632 |
| **Journal Text** | *"honestly not much change"* |
| **Metadata** | sleep=5.0h, stress=3, energy=1, time=night, ambience=rain |
| **True Label** | emotional_state=`mixed`, intensity=`3` |
| **Predicted** | emotional_state=`restless`, intensity=`5` |
| **Confidence** | 0.296 |
| **Error Category** | `short_vague_input` |

**Why Model Failed:** The journal entry is very short (< 5 words): 'honestly not much change'. There is insufficient text information for the model to make a confident determination. The prediction 'restless' is essentially a guess driven mainly by metadata, which may not fully capture the nuance of 'mixed'.

**Suggested Improvement:** For short-text inputs: (1) give much higher weight to demographic and physiological metadata features, (2) use a separate 'short-text model' trained specifically on minimal-text inputs, (3) always flag these as uncertain and request more detail from the user via a follow-up prompt.

---

### Case #8
| Field | Value |
|---|---|
| **ID** | 514 |
| **Journal Text** | *"felt good for a moment"* |
| **Metadata** | sleep=8.0h, stress=1, energy=3, time=morning, ambience=forest |
| **True Label** | emotional_state=`neutral`, intensity=`4` |
| **Predicted** | emotional_state=`calm`, intensity=`5` |
| **Confidence** | 0.316 |
| **Error Category** | `noisy_label` |

**Why Model Failed:** This appears to be a labelling inconsistency. The predicted 'calm' seems plausible given the text and metadata (stress=1.0, energy=3.0). There may be a human annotation error or the true emotional state label reflects temporal complexity (e.g., transitioning between states) that a single label cannot capture. The model is arguably making a reasonable prediction.

**Suggested Improvement:** Implement label smoothing during training to reduce overconfidence on potentially noisy labels. Use inter-annotator agreement metrics to identify consistently mislabelled examples and clean the dataset. Consider multi-label annotation.

---

### Case #9
| Field | Value |
|---|---|
| **ID** | 701 |
| **Journal Text** | *"honestly breathing slowed down."* |
| **Metadata** | sleep=6.0h, stress=2, energy=2, time=afternoon, ambience=cafe |
| **True Label** | emotional_state=`focused`, intensity=`3` |
| **Predicted** | emotional_state=`restless`, intensity=`4` |
| **Confidence** | 0.385 |
| **Error Category** | `short_vague_input` |

**Why Model Failed:** The journal entry is very short (< 5 words): 'honestly breathing slowed down.'. There is insufficient text information for the model to make a confident determination. The prediction 'restless' is essentially a guess driven mainly by metadata, which may not fully capture the nuance of 'focused'.

**Suggested Improvement:** For short-text inputs: (1) give much higher weight to demographic and physiological metadata features, (2) use a separate 'short-text model' trained specifically on minimal-text inputs, (3) always flag these as uncertain and request more detail from the user via a follow-up prompt.

---

### Case #10
| Field | Value |
|---|---|
| **ID** | 564 |
| **Journal Text** | *"kinda calm now"* |
| **Metadata** | sleep=5.0h, stress=4, energy=3, time=afternoon, ambience=rain |
| **True Label** | emotional_state=`overwhelmed`, intensity=`1` |
| **Predicted** | emotional_state=`focused`, intensity=`5` |
| **Confidence** | 0.286 |
| **Error Category** | `short_vague_input` |

**Why Model Failed:** The journal entry is very short (< 5 words): 'kinda calm now'. There is insufficient text information for the model to make a confident determination. The prediction 'focused' is essentially a guess driven mainly by metadata, which may not fully capture the nuance of 'overwhelmed'.

**Suggested Improvement:** For short-text inputs: (1) give much higher weight to demographic and physiological metadata features, (2) use a separate 'short-text model' trained specifically on minimal-text inputs, (3) always flag these as uncertain and request more detail from the user via a follow-up prompt.

---