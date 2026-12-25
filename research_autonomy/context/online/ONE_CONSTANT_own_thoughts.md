# Is "the older model plus one constant" a known control? Own thoughts, written before any search
2026-12-24, by the lead. Nothing here was looked up. [M] = from memory, may be wrong.

**What the paper does.** A new general model claims less size error than an older one. We give the older model one constant (in ln depth), fitted on *other* data sets, and ask whether the new one is still better. The title and first contribution rest on this control.

**Where I expect something close**
1. *Depth learned from video without true metres.* Such models have no unit, so each photo is rescaled to the truth. I remember papers that use one fixed scale for the whole test set, taken from the training set, instead of one per photo [M]. That is one constant, but for a model without metres, and mostly on the same data set.
2. *Stereo-trained models* with a fixed base length: one known factor turns their output into metres [M]. A constant, but known from the rig, not fitted as a control.
3. *Metric models moved to a new domain:* one factor per domain, fitted on a few photos of that domain [M]. The aim is a better model, not a test of a claim.
4. *Bias correction* in weather and climate models: take off the mean error before comparing two models. Old and common. The idea is not ours in general.

**What would be new, if anything:** only the use as a control for a *claimed gain* between general models that already predict metres, with the constant fitted on other data sets, and the finding that it removes a good part of such gains.

**What would sink the claim:** one paper that compares two metric models after giving the older one a constant from elsewhere, or that says a gain in metric depth is mostly a global bias.

**What the paper says now** (section 2): "we did not find such a control for general models that already predict metres. That does not prove that neither exists." So a hit would mean one more citation and a softer first contribution, not a wrong result.
