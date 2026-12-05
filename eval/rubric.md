# Scoring Rubric — Virtual Try-On Outputs

> **DRAFT written by Claude at the owner's request (D-015). The owner must read and edit this before any
> output is produced.** Once outputs exist, do not change the definitions, only add clarifying examples.
> Defining "acceptable" after seeing results is how goalposts move.

## How to score
- Score every output **1–5** on each of the four criteria below, independently.
- View at **100% for overall impression**, then **200% along the mask boundary** (neckline, shoulders, sleeve openings, hem, torso sides).
- Score what you see, not what the pipeline was trying to do. Do not average in your head: a perfect garment with a bad neckline still gets a low boundary score.
- **A 3 is the bar for "acceptable for the prototype."** 4 is good, 5 is indistinguishable from a real photo.
- If unsure between two scores, take the lower one.

---

## 1. Garment fidelity — is it *that* garment?
Does the worn garment match the reference image in colour, pattern, print, neckline shape, sleeve length and fabric texture?

| Score | Meaning |
|---|---|
| 1 | Wrong garment. Different colour family, missing/invented pattern, or wrong neckline type (crew vs V). |
| 2 | Same kind of garment but clearly off: noticeable colour shift, pattern warped or partly missing, print unrecognisable. |
| **3** | **Recognisably the same garment at normal viewing size.** Colour close (a side-by-side shows a small shift), pattern/stripes present and roughly correct in scale and direction. Text/logos may be garbled but are in the right place and size. Neckline and sleeve length are the right type. |
| 4 | Matches closely. Colour and pattern correct; stripes follow the body naturally; small print details slightly soft. |
| 5 | Indistinguishable from the reference, including texture and print detail. |

## 2. Boundary cleanliness — are the edges invisible?
Where generated pixels meet copied pixels: neck-to-collar junction, shoulders, sleeve openings onto the arm, torso sides against the background, hem.

| Score | Meaning |
|---|---|
| 1 | Obvious seam, halo, or old garment visible (bleed-through) at normal viewing size. |
| 2 | Visible problem at normal size on looking closely: a brightness step, coloured fringe, or old-garment sliver at one boundary. |
| **3** | **Clean at normal viewing size.** At 200% you can find a faint step, slight softness, or a few-pixel fringe in one place, but no old-garment colour shows anywhere and the neck-to-collar junction looks continuous. |
| 4 | Clean at 200% except for something you have to hunt for. |
| 5 | No boundary findable even at 200%. |

> Any visible old-garment colour/texture (bleed-through) caps this score at **2**.

## 3. Shadow plausibility — does it sit *on* the body?
Contact shadows and shading: under the chin/collar, under sleeve openings onto the arm, folds at the waist, the garment edge against the background, and consistency with the photo's lighting direction.

| Score | Meaning |
|---|---|
| 1 | Looks pasted on: flat, no shading, or lighting from the wrong direction. |
| 2 | Some shading but a key contact shadow is missing (typically under the collar or the sleeve openings), so the garment floats. |
| **3** | **Reads as worn at normal viewing size.** Contact shadows are present at the collar and sleeve openings and lighting direction matches the face/arms. Shadow intensity or fold placement may be slightly off. |
| 4 | Shading and folds look natural; only a trained eye would question one detail. |
| 5 | Lighting, folds and contact shadows are fully consistent with the rest of the photo. |

## 4. Overall believability — would a shopper accept it?
Gut check at normal viewing size, after scoring the three criteria above. Includes body shape/anatomy: shoulder seam on the shoulder point, sleeve opening perpendicular to the arm, horizontal hem, natural silhouette.

| Score | Meaning |
|---|---|
| 1 | Obviously fake or distorted; something anatomically wrong (shifted shoulders, broken arm line, warped torso). |
| 2 | Looks edited at a glance; one clear flaw draws the eye. |
| **3** | **A casual viewer would accept it as a photo of this person in this shirt.** A careful viewer might notice one minor oddity. Shoulder seams and hem in plausible places. |
| 4 | Believable to a careful viewer. |
| 5 | Could be used as a product photo. |

---

## Automatic fails (score all four as 1, note the reason)
- Face, hair, hands or background outside the garment area changed (this means the preservation invariant is broken; report it as a bug).
- The output is a different person, pose, or framing from the input.

## Recording
Record scores in a CSV next to the run outputs: `run_id, fidelity, boundary, shadow, believability, notes`.
Note *where* a problem is (e.g. "left sleeve opening", "neckline"); that is what makes a failure fixable.
