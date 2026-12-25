# Idea inbox

Write an idea here in plain language, one per `##` heading, and leave the box
unchecked. The loop takes your ideas before its own, oldest first. When one has
been tried, the box is ticked, a one-line outcome is added under the heading,
and a short report lands in `ideas/reports/`.

You do not need to say how to build it. "Try X" is enough — the researcher
turns it into a model.

---

## [x] Tell the model which protons are neighbours, not just where they are

_Tried: j_coupling_graph_generator, the first model ever to get above zero — the right molecule was in its five guesses 13.2% of the time (ignoring stereochemistry)._

The J values in a peak list say which hydrogens couple to each other, which is
really a graph of who is next to whom. Right now that is handed over as a list
of numbers. Try giving the model the graph itself.

## [x] Make the model say when it does not know

_Tried: the model that came out of it only ever returned molecules it had already seen, so it could not score at all on the frozen test set. The calibration part of the idea comes back below, as its own idea._

Five guesses with probabilities is what we want, but a chemist also needs to
know when none of the five is worth trusting. Try a model that keeps some
probability back for "none of these" and see whether the calibration gets
better without losing accuracy.

## [ ] Train on roughed-up copies of the clean spectra

The best model so far gets the answer right 19.5% of the time on the simulated
NMRTrans spectra but only 13.0% on the real NMRShiftDB2 ones. Real spectra are
messier: couplings are not resolved, peaks sit on top of each other, shifts
move with the solvent. Try making deliberately degraded copies of the clean
training spectra — drop the J values, merge peaks that are close together,
shift everything a little — and train on those as well as the originals.

## [ ] Work out how many hydrogens each peak stands for, before guessing a molecule

How many hydrogens a peak accounts for is the strongest single clue in a
spectrum, and it adds up to the whole formula. The models reach for it last, if
at all. Try a model that first predicts the hydrogen count behind each peak,
and only then builds a molecule that has to match those counts.

## [ ] Guess the skeleton first, then fill in the details

22.5% of the best model's answers are right if stereochemistry is ignored, but
only 16.6% if it is not — so a fair share of near-misses are the right molecule
with a bond drawn the wrong way round. Try splitting the job in two: first get
the bare skeleton of the molecule, then a second step that settles the details
on top of it.

## [ ] Check a guess by predicting its spectrum back

Instead of only going spectrum to molecule, go the other way as well: take each
of the five guesses, predict what its spectrum would look like, and compare
that to the spectrum actually measured. Keep the guesses that match. This is
the only way to tell two mirror-image or otherwise near-identical molecules
apart from one spectrum, which is where a lot of the remaining misses are.

## [ ] Combine what the two best models do

The two best models read the spectrum in completely different ways — one as a
list of peaks with their couplings, one as a picture of the whole curve — and
score about the same. That usually means they are right about different
molecules. Take the two best models so far and write one model that keeps what
works in both.

## [ ] Say how sure it is, for each of the five guesses

Five guesses are only useful to a chemist if the probability on each one can be
believed: 70% should mean right about seven times out of ten. Try a model whose
probabilities are fitted on held-out data rather than taken straight out of the
network, and see whether the probabilities become honest without the accuracy
dropping.

## [ ] Let it learn from its own confident answers

There are far more real spectra around than there are spectra with a known
answer. Try this: run the best model over spectra whose molecule we do not
know, keep only the answers it is very confident about, and train on those as
if they were true. Never on the frozen test set — that set stays untouched.

## [ ] One model that reads the spectrum several ways at once and pools the answers

The four models that score read the spectrum in completely different ways — as
a list of peaks, as a picture of the whole curve, as a coupling graph — and
land within a few points of each other. That usually means they are right about
different molecules. Try one model that reads the spectrum in two or three of
those ways at once, lets each reading propose its own five molecules, and then
pools them: a molecule proposed by more than one reading gets pushed up the
list.

(Pooling the *existing* models' answers is a separate job, in
`ideas/harness-inbox.md`, because their guesses are not saved anywhere yet.
This idea is the version that can be built as a single model today.)

## [ ] Grow a spectrum simulator the whole project can use as a judge

Predicting a spectrum from a known molecule is a much easier problem than the
one we are trying to solve, and it would let any model check its own guesses:
predict the spectrum of each candidate and keep the ones that match what was
measured. Build that simulator as a part in its own right, inside a model to
begin with, and make it good — it is meant to be lifted out afterwards and
handed to every other model as a shared judge, so write it as something that
takes a molecule and returns a spectrum, and nothing else.

## [ ] Make it worth something to keep quiet rather than guess wrong

A chemist can work with "I don't know". A confident wrong answer costs them an
afternoon. So a model that keeps a sixth slot for "none of these five" and
means it is worth more than one that always fills all five.

This was tried once before and the model that came back could only return
molecules it had already seen, so it scored zero for an unrelated reason. It is
worth trying again now that models actually generate structures: hold some
probability back for "none of these", fit that on held-out data, and aim for a
high right-rate among the answers it is confident about.

The catch, and it is the whole difficulty: a model that abstains on everything
is useless, and the score must not reward that. Keep answering most of the
spectra — the share answered is reported as `coverage`, and if it falls far
below what the models already manage, nothing has been gained. The aim is a
model that is right more often *when it speaks*, not one that speaks less.
