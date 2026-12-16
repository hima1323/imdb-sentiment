# Design review: Review Lens

A structured critique of the demo app (`app/streamlit_app.py`), written with the
design-critique framework, and what was changed as a result.

**Inspiration.** The saliency views of [AllenNLP Interpret](https://allenai.github.io/allennlp-website/interpret)
(one review, every token shaded, several attribution methods side by side) and Captum's text
visualisation (a signed colour scale with a legend). Review Lens keeps the idea and uses its
own layout and colours.

## Overall impression

The page answers its question in the first screen: paste a review, get a verdict, see the
words behind it. The biggest risk was speed (leave-one-word-out on DistilBERT means hundreds
of transformer passes on a CPU) and colour being the only carrier of meaning.

## Usability

| Finding | Severity | Change made |
|---|---|---|
| Leave-one-word-out on DistilBERT costs one forward pass per word; a long review would take minutes on Streamlit Cloud's CPU | 🔴 Critical | Neural models default to integrated gradients (32 passes whatever the length); occlusion on DistilBERT is capped at the first 120 words |
| A blank page until the user writes something | 🟡 Moderate | Five example chips (mixed verdict, negation, sarcasm, glowing, damning) and a pre-filled mixed review, so the first screen already shows a result |
| Users cannot tell how good each model is when they pick one | 🟡 Moderate | The model picker shows each model's test accuracy |
| "Why" is only half the story without a counterfactual | 🟢 Minor | "What if we remove the strongest word?" re-scores the review without it and says whether the verdict flips |

## Visual hierarchy

- **What draws the eye first:** the verdict card (label in 1.6 rem semibold, then a
  probability meter). Correct: it is the answer.
- **Reading flow:** verdict → highlighted review → top-words chart → counterfactual. Each
  step answers the next natural question.
- **Emphasis:** one accent pair (blue for positive, orange for negative) and greys
  elsewhere; no decorative colour.

## Consistency

| Element | Issue | Change made |
|---|---|---|
| Colour | Red/green is the default sentiment pair but fails for red-green colour blindness | Blue `#2563eb` / orange `#ea580c` everywhere: highlights, chart bars, meter ends |
| Meter pin | Used a theme variable that is not defined in every Streamlit version | `currentColor`, so it follows light and dark themes |
| Compare view | Mixed explanation methods could look like one scale | The legend says each model is shaded on its own scale and names the method |

## Accessibility

- **Colour contrast:** highlight opacity is capped at 0.8. Black text on the strongest blue
  blend is about 5.6:1 and on the strongest orange about 7.6:1; white text in dark mode is
  about 7:1 and 5.5:1. All pass WCAG AA for body text.
- **Not colour alone:** the sign of every word also appears in the bar chart labels, the
  word-score table and each word's tooltip.
- **Meter:** has `role="img"` and an `aria-label` with the probability.
- **Text:** 1.02 rem with line height 2.0 inside the review box, so shaded words stay
  legible.

## What works well

- One idea per screen region; nothing competes with the verdict.
- The same review can be checked across three very different models in one click.

## Next steps

1. Show a token-level view for DistilBERT (word pieces) for readers who want the raw
   attributions.
2. ~~Let the user download an explanation as CSV.~~ Done: "Download as CSV" under
   "All word scores".
