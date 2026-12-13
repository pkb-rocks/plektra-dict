# plektra-dict

Asset repository for Plektra dictionaries (`.dict`), keyboard layouts (`.json`) and optional language models (`.zip`).

This repo is the companion to the main app repo (`pkb-rocks/plektra`) and is used to keep APK size under control by distributing large assets separately through GitHub Releases + GitHub Pages manifests.

## Language packs

Choose one language for offline predictions, or use a bilingual package if
you switch to English while typing. The [v4 release](https://github.com/pkb-rocks/plektra-dict/releases/tag/v4)
offers individual models for German, English, French, Spanish, Italian, Dutch,
Polish, Portuguese and Russian. The [v3 release](https://github.com/pkb-rocks/plektra-dict/releases/tag/v3)
pairs each of the other eight languages with English.

Typing with
the built-in dictionaries works without a model. After installation, the model runs
locally. A missing dictionary is installed alongside the model. Imported dictionaries
are preserved.

The app reads the [model catalog](https://pkb.rocks/plektra-dict/models-manifest.json).
It verifies the download and the two payload hashes, checks the tokenizer and runs
a multi-token inference before switching versions. Removing a model leaves the
dictionaries in place. The archive includes the model card, the GPL-3.0-only license
and the exact training source revision. The models use [Tatoeba](https://tatoeba.org/)
sentences by Tatoeba contributors under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).

### Training a single language

The [trainer](tools/lm_training/train_refined_lm.py) supports German, English,
French, Spanish, Italian, Dutch, Polish, Portuguese and Russian individually.
Each run reads one Tatoeba detailed sentence export, trains its own tokenizer
and uses a code-switching ratio of zero. It does not use translation links.
The [published catalog](https://pkb.rocks/plektra-dict/models-manifest.json)
lists the packages currently available.

Generate the independent evaluation sets from the same raw snapshot before
training. Set `RAW` to the directory containing the compressed Tatoeba exports.

```sh
python tools/lm_training/build_heldout.py --raw-dir "$RAW" --out-dir heldout \
    --monolingual --languages de en fr es it nl pl pt ru
```

Exclude the corresponding held-out set and the fixed regression cases before
training. Pass `tools/lm_training/additional_next_word_cases.jsonl` as an
extra evaluation blocklist. Preserve the input digests, training parameters,
source revision and export comparisons in the model card. The manifest builder
checks the package against its language and source before publishing.

### What was tested for v4

The [v4 evaluation](sources/models-v4.json) links the nine packages to their
source revision, checksums and test inputs. Each model was trained without its
held-out sentences, the public regression cases or the extra next-word prompts.
English training also excluded the dedicated English spelling cases.

The report compares bits per character against v3 on the same sentences,
using 120 documents per group. This measure accounts for the different
tokenizers. Lower values mean the model assigned more probability to those
sentences. Earlier training splits may overlap some test sentences, as
described below. The next-word and correction samples are too small to
estimate performance in everyday use. Each individual model also passed a
comparison of the quantized Android export with the training weights.

The report also gives a second next-word comparison under `matchedNextWord`.
For each general held-out sentence, keep matches of `\S+` after the first two
words. Strip trailing punctuation (`.,!?:;…»”")`), lowercase and keep words of
at least two characters that fully match `CLEAN_WORD_RE` in
[the evaluator](tools/lm_training/evaluate_lm.py). Skip sentences with no
eligible words. Select the zero-based candidate at the sentence ID modulo
the number of candidates. Give each model the original text up to that word
with trailing whitespace removed, then call `predict_next_words_onnx`.
Count exact lowercased matches in the first position and the first three.
Words that the tokenizer cannot propose on their own stay in the denominator.
These prompts were chosen separately from the fixed regression cases. A model
can do better on sentence scores and worse at predicting the next word.

### What was tested for v3

The [v3 evaluation](sources/models-v3.json) identifies each archive and the
evaluation inputs by SHA-256. German + English and French + English use new
training runs. The trainer excluded the evaluation sentences and the fixed
regression prompts. Their exports were checked against the training weights at
all token positions and on multi-token corrections.

Spanish, Italian, Dutch, Polish, Portuguese and Russian retain their earlier
weights. The training split for those runs may overlap the later sentence
samples. Their perplexities are comparison measurements. All eight exports use
the same Android interface and support offline inference.

The sentence scores include bits per character (BPC) and token perplexity
(PPL). For different tokenizers, compare BPC. Ranking and next-word results
count hits on small, fixed sets of candidates or prompts. The extra eight
next-word cases per archived language are diagnostic. Only complete single-token
targets count as reachable. These scores describe the standalone model.
The keyboard also uses dictionaries, personal suggestions and safeguards
against replacing valid words.

### Publishing a model update

Build the archive and checksum with the
[training tools](https://github.com/pkb-rocks/plektra/tree/main/tools/lm_training).
Each release uses a new numeric tag, for example `v4`. Keep the name
`plektra_lm_fr_en.zip` stable across French updates and supply its matching
`plektra_lm_fr_en.zip.sha256`. Record the corresponding languages, architecture,
license and display metadata in `docs/models-metadata.json`.

Run the following checks using Python 3.11 or newer from the repository root.
Set `BUNDLES` to a directory containing only the archives and their checksum files.

```sh
python3 -m pip install -r requirements-models.txt
python3 -m unittest discover -s tests
mkdir -p .local-work
cp docs/models-manifest.json .local-work/preview.json
python3 update_manifests.py --owner pkb-rocks --repo plektra-dict --release-tag v4 \
  --local-dir "$BUNDLES" --models-manifest .local-work/preview.json
```

Check the archive against the Kotlin model loader and the release APK.
Compare every source revision with the public repository. Attach all ZIPs and
checksums to the same draft before publishing. For v4, include the nine single-language archives and their nine checksums.
The v3 release keeps its eight bilingual archives and eight checksums. The workflow re-reads public bytes,
checks sizes, checksums, metadata, published source hashes, Android archive limits and native inference,
then commits changed manifests to the default branch and requests a Pages rebuild.
It retains entries from earlier releases for languages absent from the update.
Reusing a published tag for different weights or rolling back the model catalog
fails the update. Confirm that the served catalog agrees with the release assets.

## Repository Roles

- `pkb-rocks/plektra`
  - App source code
  - Bundled/default assets used directly in the APK
  - Locale integration (`method.xml`, `strings.xml`, `locale_layout_mapping.json`)
- `pkb-rocks/plektra-dict` (this repo)
  - Release-distributed dictionaries (`dicts/*.dict`)
  - Release-distributed layouts (`layouts/*.json`)
  - Manifests served via GitHub Pages (`docs/*.json`)

## Folder Layout

- `dicts/`: dictionary binaries to upload as release assets (`*_base.dict`)
- `layouts/`: downloadable keyboard layouts (`*.json`)
- `sources/`: curated word supplements used to maintain base dictionaries
- `scripts/`: helper scripts for rebuilding dictionary assets
- `docs/dicts-manifest.json`: generated dictionary manifest (GitHub Pages)
- `docs/layouts-manifest.json`: generated layout manifest (GitHub Pages)
- `docs/dicts-metadata.json`: manually maintained dictionary display metadata
- `docs/APP_INTEGRATION.md`: app-side retrieval/integration notes
- `docs/RELEASE_PROCESS.md`: release + manifest automation details

## Corpus Sources and Credits

### English, German and Italian base dictionaries

Plektra derives its three bundled dictionaries from the [Android Open Source Project LatinIME v54 word lists](https://android.googlesource.com/platform/packages/inputmethods/LatinIME/+/127336e9f29d69607eab55982324b210279ae8c5/dictionaries/).
For each of `de`, `en` and `it`, the first 50,000 entries after a stable sort by descending
frequency in `<language>_wordlist.combined.gz` match the original Plektra lists.
Plektra normalizes words, indexes prefixes and serializes the data as CBOR.
The English primary index excludes five archaic forms. The German dictionary includes
the separately credited supplement below.

The [upstream package](https://android.googlesource.com/platform/packages/inputmethods/LatinIME/+/127336e9f29d69607eab55982324b210279ae8c5/Android.bp)
declares Apache-2.0. Its complete notice, including the attribution to Lexiteria LLC,
is reproduced in [`LatinIME-NOTICE.txt`](sources/LatinIME-NOTICE.txt). The upstream notice does not specify which languages
the additional attribution covers.

### German everyday words

The German supplement uses 265 ranks from [Hermit Dave’s FrequencyWords, German 2018](https://github.com/hermitdave/FrequencyWords/blob/525f9b560de45753a5ea01069454e72e9aa541c6/content/2018/de/de_50k.txt).
The source data and adapted rank data are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Plektra selected words, adjusted capitalization and mapped ranks to capped frequency bands.
Eight additional entries have editorial frequencies. The ranking is based on
[OPUS OpenSubtitles](https://opus.nlpl.eu/OpenSubtitles/), with data from [OpenSubtitles](https://www.opensubtitles.org/).
See P. Lison and J. Tiedemann, *OpenSubtitles2016*, LREC 2016.

### Additional dictionaries

Some dictionary assets are built from public monolingual corpora.
For this project we use data from the Leipzig Corpora Collection where applicable.

Reference:

- D. Goldhahn, T. Eckart, U. Quasthoff: *Building Large Monolingual Dictionaries at the Leipzig Corpora Collection: From 100 to 200 Languages*. Proceedings of LREC 2012, 2012.

Source:

- https://wortschatz-leipzig.de/de/download/

The Czech, Hungarian, Swedish and Turkish dictionary assets are built from the top 50,000
frequency-ranked, letter-only entries in these Leipzig Corpora Collection
frequency lists:

- `cs_base.dict`: `ces_news_2023_1M/ces_news_2023_1M-words.txt`
  from `ces_news_2023_1M.tar.gz`
  (`0625e5f1e76a5e574268912e99af686ae9a15e980bbd9c8d177f880e78af2f84`)
- `hu_base.dict`: `hun_news_2023_1M/hun_news_2023_1M-words.txt`
  from `hun_news_2023_1M.tar.gz`
  (`cc9a1d3e38b3e1ae704bf6c7de03ec70a498f05a2f699dea0ccb6666b304b8a8`)
- `sv_base.dict`: `swe_news_2023_1M/swe_news_2023_1M-words.txt`
  from `swe_news_2023_1M.tar.gz`
  (`899447b8d42d2acca48d0c193a571678cac814e761329895d0e55ac37ad075c9`)
- `tr_base.dict`: `tur_news_2023_1M/tur_news_2023_1M-words.txt`
  from `tur_news_2023_1M.tar.gz`
  (`abfae1f81bb7222c984afb40a06cc8d0e54376d43ea3f9b35e88412863f0b68e`)

The Greek dictionary asset (`el_base.dict`) is built from the top 50,000
frequency-ranked, letter-only entries in the eellak GSOC 2019 Greek spelling
dictionary with frequencies (`data/spell_dict_with_freq.dic`).

Reference:

- Konstantinos Agiannis et al.: *Development of a Greek open source Morphological dictionary and application of it to Greek spelling tools*, GSOC 2019.

Source:

- https://github.com/eellak/gsoc2019-greek-morpho

License:

- Source code: GPLv3
- Produced morphological database: CC BY-SA 3.0

The German dictionary asset (`de_base.dict`) extends the `v1` base dictionary
(`8c1463df544915197822d41ff2ec3ca498d9ac43c25dddfe81d6a16540166307`, 50,000 entries)
with a curated, bounded supplement of 273 everyday German words in contemporary
German orthography (`sources/de_base_everyday_words.json`). The `v1` German
dictionary suffered from a lowercase initial-umlaut filter defect that left only
11 lowercase words starting with an umlaut (`2` with `ä`, `1` with `ö`, `8` with `ü`)
out of 50,000 entries, and omitted common conversational and time words such as
`vorgestern`, `übermorgen`, `danke`, `hallo`, `Abend`, and 2nd-person verb forms.
Words were selected from `dict_backup/de_base.json` in `pkb-rocks/plektra` (a legacy
conversion of the German 2018 FrequencyWords list credited above, original SHA-256
`d9e50546fd7e8b6fe6542a2b33c51d1331092b2a3916ec09f80d97856068705b`), plus 8 conservative everyday calendar/time words without a rank
in that list. Ranked words derive their frequency from their `dict_backup/de_base.json`
rank via the `v1` `de_base.dict` rank-to-frequency curve (median per `v1` rank band,
capped at 160, with collision caps below `Horst`=112 and `musst`=82); unranked words
keep conservative values (`82..86`).

To rebuild `dicts/de_base.dict` deterministically from the verified `v1` base file:

```sh
git show v1:dicts/de_base.dict > /tmp/de_base_v1.dict
python3 scripts/apply_dict_supplement.py \
  --input /tmp/de_base_v1.dict \
  --expected-input-sha256 8c1463df544915197822d41ff2ec3ca498d9ac43c25dddfe81d6a16540166307 \
  --supplement sources/de_base_everyday_words.json \
  --output dicts/de_base.dict
```

## Cross-Repo Workflow (Practical)

### 1. Add language support in `plektra`

In the app repo:

- add layout JSON under `app/src/main/assets/common/layouts/`
- add locale mapping in `app/src/main/assets/common/locale_layout_mapping.json`
- add IME subtype label in `app/src/main/res/values/strings.xml`
- add subtype in `app/src/main/res/xml/method.xml`
- add translations (`values-xx/strings.xml`) as needed
- optionally add dictionary assets to the app PR if immediate bundled support is required

Notes:

- Be careful with `app/src/main/assets/common/variations/variations.json`:
  - it is global, not locale-scoped
  - locale-specific characters can unintentionally affect other languages
- Prefer putting language-specific reachability into the layout (multi-tap) where possible.

### 2. Move downloadable assets into `plektra-dict`

In this repo:

- add `dicts/<lang>_base.dict`
- add `layouts/<layout>.json` (must include `name` + `description`)
- add dictionary metadata in `docs/dicts-metadata.json`:
  - `name`
  - `shortDescription`
  - `languageTag`

Notes:

- `docs/dicts-manifest.json` and `docs/layouts-manifest.json` are generated from releases.
- Manual edits to manifests should be rare (e.g. typo correction) and ideally followed by the next automated release update.

### 3. Publish release in `plektra-dict`

- create a GitHub Release
- upload the new `.dict` / `.json` assets
- publish release

The GitHub Actions workflow runs `update_manifests.py` and updates:

- `docs/dicts-manifest.json`
- `docs/layouts-manifest.json`

These manifests are consumed by the app via GitHub Pages.

## Maintainer Checklist (Before Merge / Release)

- layout JSON parses and contains `name` / `description`
- no empty or invalid multi-tap entries
- locale integrations in `plektra` keep existing locales intact (merge conflicts often happen here)
- translation files have valid format placeholders (`%1$s`, `%1$d`, etc.)
- `dicts-metadata.json` contains metadata for any new dictionary IDs

## Initial Plektra release

The first release, `v1`, contains all 19 dictionaries and the 16 layouts in the
last upstream manifests. Assets are copied byte for byte from Pastiera's
published releases and checked against their original SHA-256 and byte count.
IDs, language tags and display metadata stay unchanged. The upstream history,
README, license and manifest snapshots preserve attribution and provenance.

```sh
python3 prepare_initial_release.py --output .local-work/releases/v1
```

This only creates local files. It does not create a GitHub repository, tag,
release or Pages deployment. See [Plektra release preparation](docs/PLEKTRA_RELEASE.md)
for the publication order and checks.

Canonical app manifests:

- `https://pkb.rocks/plektra-dict/dicts-manifest.json`
- `https://pkb.rocks/plektra-dict/layouts-manifest.json`
- `https://pkb.rocks/plektra-dict/models-manifest.json`
