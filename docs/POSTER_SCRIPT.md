# Poster talk script: "Does the Model Look Where It Answers?"

Speaker notes for presenting the idea-1 poster. Stage directions in [brackets] say where to point.
All numbers are V* Bench (191 questions) with Qwen3-VL-8B-Instruct unless noted.

---

## 30-second version (for people walking by)

> Vision-language models shrink big photos to about a thousand visual tokens, so a small object can end up smaller than one token, and Qwen3-VL gets only 71% on V*, a benchmark of questions about tiny objects.
> We found the problem is not seeing the object but *finding* it. So we let the model locate the object at higher resolution, crop that region, and answer from the normal image plus the zoomed crop.
> With no training at all, accuracy goes from 71.2% to 89.0%. [point to the conclusion box]

---

## Full walkthrough (about 3 minutes)

### 1. Motivation (left column, top)

> [point to the clock photo]
> Here is a typical V* question: "What is the color of the clock?" The clock is this tiny thing in the shop window. After the model resizes the image to about 1,000 visual tokens, the clock covers less than half of one token.
> The model's attention peaks over here, on a door, and it answers "black". The true answer is green.
>
> In our midterm we found that when the attention peak lands on the object, the model is right 84% of the time; when it lands elsewhere, only 61%.
> So the question for this project was: is looking in the wrong place actually the *cause* of the errors, or is the real problem that the model can't *find* the object?

### 2. Data and methodology (left column, bottom)

> We evaluate on V* Bench: 191 multiple-choice questions on high-resolution images, about 2,250 by 1,600 pixels. Two thirds of the target objects cover about one token or less.
> For training, we built VG-needle, 4,000 small-object questions from Visual Genome boxes.
> We always compare against controls that use the same number of tokens, a ViCrop-style attention crop, and an upper bound that crops the ground-truth box. All significance tests are paired McNemar tests on the same questions.

### 3. Proposed method (centre column)

> [point to the three-step figure]
> Our method has three steps.
> **One, locate:** we ask the model for the bounding box of the object, but on a higher-resolution copy of the image, about 2,000 tokens.
> **Two, zoom:** we crop that box from the original image and resize it to 256 tokens.
> **Three, answer:** the frozen model answers from the normal 1k-token image plus the zoomed crop.
>
> In this example the scarf is 0.4 tokens. Answering directly, the model says "yellow", even if you give it 2,000 tokens. With the crop, the same frozen model says "green".
>
> [point to the equation] Formally, the box comes from the high-resolution pass, and the answer comes from the frozen model conditioned on the low-resolution image and the zoom. The answering model is never changed.
>
> We also tried three small LoRAs, each trained in about 20 minutes on one GPU: one that improves the locator, one that only pulls attention onto the object with no answer labels, which is our causal test, and a standard answer fine-tuning baseline.
>
> [point to the "why it works" chart] Why does this work? If you cut out the true region from the *same* low-resolution pixels and enlarge it, accuracy jumps from 71% to 91%. The information is already there. And when the model's own crop contains the object, it answers 97.6% correctly; when the crop misses, only 48%. So the bottleneck is finding, not seeing.

### 4. Results (right column)

> [point to chart 1] **Main result:** locating at 2k tokens and zooming takes accuracy from 71.2% to 89.0% without any training. That is +17.8 points, with a 95% confidence interval of +12 to +24. Adding the grounding LoRA gives 91.6%, but that extra 2 points is not significant. The ground-truth box gives 95.3%, so there is still some room in the locator.
>
> [point to chart 2] **Where to spend tokens:** if you spend the extra tokens on answering directly, you get 80% at 2k tokens and 84% at 3.3k. Spending the same tokens on *locating* gives 89%. 2k tokens are already enough to locate.
>
> [point to chart 3] **Attention is a symptom, not a cause:** when we train only the attention to land on the object, attention accuracy goes from 46% to 73%, but answer accuracy doesn't improve. When we train on answers, attention improves as a side effect. So looking at the object is something that happens once the model has found it, not what makes it right.

### 5. Conclusion (right column, bottom)

> To sum up: find first, then look. A frozen VLM goes from 71.2% to 89.0% on V* just by locating at higher resolution and zooming.
> The main limitations: we tested one model on one high-resolution benchmark.

---

## Likely questions

**Q: Isn't this just using more compute?**
A: We control for that. Answering directly with the same 2k tokens gives 80.1%; using them to locate gives 89.0% (p = 0.003). Even direct answering at 3.3k tokens is only 83.8%. The total cost is one 2k-token locate pass plus a ~1.25k-token answer pass.

**Q: How is this different from ViCrop?**
A: ViCrop crops where the attention points. We showed attention is often wrong for tiny objects (it lands on the object only 46% of the time), so the attention crop gets 77.5%. Asking the model for an explicit box at higher resolution is much more accurate: the box hits the object 82% of the time at 2k tokens.

**Q: Why does resolution matter so much for locating?**
A: The box hit rate goes from 66.5% at 1k tokens to 81.7% at 2k and 88.5% at 3.3k. At 1k tokens the object is under one token, and training can't recover detail that isn't in the input: the grounding LoRA barely changes the 1k hit rate (66.5% → 67.0%).

**Q: How do you measure "looks right"?**
A: We take the attention from the object-name tokens to the image tokens, averaged over layers 13–22 and all heads, and check whether its peak falls inside the ground-truth box.

**Q: Does it work on every question type?**
A: Yes, the gain has the same direction everywhere: color questions 73.9% → 90.4%, relative-position questions 67.1% → 86.8%. The smallest third of objects improves the most, 53.1% → 76.6%, but that is also where most of the remaining errors are.

**Q: What about other datasets?**
A: On our Visual Genome questions the gain was only about +3 points and not significant. Those images are small, about 164 tokens natively, so there is no extra resolution to search in. The method needs images with more pixels than the model normally uses.

**Q: Is the improvement statistically solid with only 191 questions?**
A: The gain over the baseline is: 37 questions fixed vs 3 broken, p = 2e-8, and the bootstrap interval stays above +12 points. Random half-splits of the questions all show a positive gain. The differences *between* our variants (89.0 / 89.5 / 91.6 / 92.7) are not significant.

**Q: What's the best number you got?**
A: 92.7%, by also fine-tuning on answers with a LoRA, but it is not significantly better than 89.0% with no training, so we report the training-free version as the main result.

**Q: What would you do next?**
A: Test on a second high-resolution benchmark such as HR-Bench, add a second zoom level for the very smallest objects, and locate both objects of relative-position questions in one pass instead of two.
