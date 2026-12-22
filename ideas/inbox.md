# Idea inbox

Write an idea here in plain language, one per `##` heading, and leave the box
unchecked. The loop takes your ideas before its own, oldest first. When one has
been tried, the box is ticked, a one-line outcome is added under the heading,
and a short report lands in `ideas/reports/`.

You do not need to say how to build it. "Try X" is enough — the researcher
turns it into a model.

---

## [ ] Tell the model which protons are neighbours, not just where they are

The J values in a peak list say which hydrogens couple to each other, which is
really a graph of who is next to whom. Right now that is handed over as a list
of numbers. Try giving the model the graph itself.

## [ ] Make the model say when it does not know

Five guesses with probabilities is what we want, but a chemist also needs to
know when none of the five is worth trusting. Try a model that keeps some
probability back for "none of these" and see whether the calibration gets
better without losing accuracy.
