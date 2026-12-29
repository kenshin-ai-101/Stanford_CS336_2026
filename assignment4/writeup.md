# CS336 Spring 2026 Assignment 4: Data Filtering Writeup

This write-up reports the Assignment 4 data-filtering experiments: inspection of Common Crawl, HTML-to-text extraction, language identification, PII masking, harmful-content filtering, Gopher quality rules, a trained fastText quality classifier, exact line and MinHash/LSH deduplication, the end-to-end filtering funnel, and a matched language-model comparison of filtered versus unfiltered data on the Paloma C4 100 domains validation set.

All raw data, intermediate corpora and tokenized `.bin` files were stored on the Modal Volume `cs336-a4-data` rather than on the local Mac. All experiments call the Assignment 4 primitives in `cs336_data/` (`extract_text_from_html_bytes`, `identify_language`, `mask_emails`, `mask_phone_numbers`, `mask_ips`, `classify_nsfw`, `classify_toxic_speech`, `gopher_quality_filter`, `train_quality_classifier`, `exact_line_deduplication`, `minhash_deduplication`). The experiment drivers are in `experiments/`, and the machine-readable results are in `results/`.

## 0. Scope, data sources, and substitutions

| Item | Stanford setup | What we used | Why |
| --- | --- | --- | --- |
| Sample WARC / WET | `/shared-data/CC/example.warc.gz` and `example.warc.wet.gz` from the URLs in the handout | The first WARC/WET pair listed in the CC-MAIN-2026-12 path files (`segments/1772687277079.88/.../CC-MAIN-20260305070756-20260305100756-00000.warc.gz` and its `.warc.wet.gz`) | The handout URLs (`segments/1741613651012.6/...`) returned **HTTP 404** when we tried to download them, so we substituted the first file pair of the same CC-MAIN-2026-12 crawl. |
| Training corpus source | 2,500 English-filtered WET files under `/shared-data/english-wet-data` | 9 raw WET files from CC-MAIN-2026-12 (the sample WET plus 8 more spread across the crawl), 173,646 documents | Scaled down to fit the Modal budget and the Mac disk; the Stanford private shared volume is not accessible outside Stanford. |
| Positive quality examples | External URLs extracted from an English Wikipedia dump, scraped with `wget` | Plain text of English Wikipedia articles from the public Hugging Face dataset `wikimedia/wikipedia` (`20231101.en`, shard 0, 156,289 articles) | Wikipedia reference pages and Wikipedia articles are both curated encyclopedic prose. Scraping tens of thousands of external URLs was not practical within the budget, and many external links are dead or non-HTML. |
| Paloma validation | `/shared-data/tokenized_paloma_c4_100_domains_validation.bin` | The same file from the public mirror `brunborg/cs336-a4` on Hugging Face (9,761,402 GPT-2 tokens) | Public mirror of the assignment file. |
| LM training | GPT-2 small-shaped model, 8x B200, 16,384 steps, about 8.6B tokens | GPT-2-small-style model from `cs336_basics` (12 layers, d_model 768, 12 heads, d_ff 2048; 162.1M parameters with untied embeddings), 2x A100-40GB in parallel (one per run), 1,536 steps x 64 x 512 = 50.3M tokens per run | Compute budget. Architecture and optimizer are identical across the two runs; only the training data differs. |

## 1. Looking at Common Crawl (`look_at_cc`)

The sample WARC contains 20,153 response records and the matching WET contains 19,637 conversion records.

### (a) First page

- **URL:** `http://020bld.cn.vauofnj.cn/html/991f998999.html` (payload type `text/html`, 14,567 bytes of HTML).
- **Still accessible?** No. From a Modal container the hostname `020bld.cn.vauofnj.cn` does not resolve (DNS error "No address associated with hostname"). The parent domain `vauofnj.cn` still answers with HTTP 200 but serves an unrelated iframe page.
- **What the raw HTML shows:** The `<title>` is a Chinese question about whether lily-pollen stains can be washed out. The markup is a templated company site: a logo with alt text naming a rubber/plastic repair shop, a search box, a navigation menu (home, about us, car audio, car accessories, car batteries, news, contact), repeated placeholder contact details ("020-123456789", "contact address" repeated three times, `admin@aa.com`), and a body made of scraped question-answer snippets about lily pollen, followed by unrelated "previous/next" links and a footer with an ICP registration number. It looks like an SEO spam page on a throwaway subdomain that stitches together copied Q&A text.

### (b) Corresponding WET record

The WET record for the same URL contains the visible text, but it mirrors the HTML structure rather than the main content: the menu items, the search prompt, stray `>` and `<` characters from a carousel control, the placeholder phone/address/email block, "previous/next article" links, "back to top", and the copyright footer all appear as separate lines around the actual Q&A text. Parts that should have been removed include the navigation menu, the placeholder contact block, the carousel arrows, the previous/next links and the footer.

Training on text like this teaches a model boilerplate patterns (menus, "log in / register", copyright lines) and repeated template phrases, which wastes capacity and can make the model generate navigation text. It also mixes unrelated snippets (lily cleaning tips, a lily encyclopedia paragraph, clickbait "previous/next" titles), which weakens document coherence. On the other hand, the page does contain some genuine instructional prose (how to remove pollen stains) and a short factual description of the lily plant, so a model could still learn useful cleaning advice and botanical facts from the main content if the boilerplate were removed.

### (c) Where this example is useful or not

It could be useful for a model aimed at Chinese household tips or SEO/spam detection, where templated pages and Q&A snippets are in-domain. It would not be useful for an English encyclopedic or educational model, because it is Chinese, spam-generated, and dominated by navigation boilerplate.

### (d) The next 25 WET records

| # | Domain | Language | Page type and notes |
| --- | --- | --- | --- |
| 1 | 021sakura.com | Chinese | Company-site news page for a website-building platform; mostly menus and ads. |
| 2 | 044mm.com | Chinese (Japanese title) | Adult video page; category menus dominate. |
| 3 | 0553njl.com | Chinese | Construction company page listing provincial science awards; long navigation tree. |
| 4 | 0553njl.com | Chinese | Same company, news article about a client thank-you letter; same navigation tree repeated. |
| 5 | 07921.cn | Chinese | Job listings site; browser warning, login/registration menus, template placeholders such as `{{loginUsername}}`. |
| 6 | 07921.cn | Chinese | Same job site, public-institution jobs listing; near-duplicate template of #5. |
| 7 | 100.ubc.ca | English | UBC centennial alumni profile of Alanna Tomblin Smith; real prose, but with alumni-menu boilerplate. **First reasonably high-quality page.** |
| 8 | 11235813.org | Russian | Forum help/search page; almost entirely interface text. |
| 9 | 123-market.ru | Russian | Brand listing on a market site; ad-block warning and category lists. |
| 10 | 128437.homepagemodules.de | German | Forum user profile with spam links. |
| 11 | 168ps.com | Chinese | Pirated video site page for a TV variety show; menus and rating widgets. |
| 12 | 198gg.com | Chinese | Adult video listing page. |
| 13 | 1pekesat-exae.mysch.gr | Greek | School helpdesk index page. |
| 14 | 2019.whitehorseartshow.com.au | English | Art-show catalog entry for a painting; short descriptive text plus menus. |
| 15 | 223hei.com | Chinese | Adult video page. |
| 16 | 250a.com | Chinese | Paid dating-course download page; paywall/"login to buy" text. |
| 17 | 26888hd3.com | Chinese | Online gambling promotion page. |
| 18 | 2e-vaucresson-garches.agse.fr | English text on a French scout site | Spam article (machine-generated English) injected into a French site. |
| 19 | 3344eh.com | none | 8 characters: "Loading". |
| 20 | 377410.com | Japanese | Tutoring-center testimonials index; list of links. |
| 21 | 37online.com | Chinese | Clickbait celebrity/gossip article. |
| 22 | 3iio8u.xyyanglao.com | Chinese | Company homepage hijacked by gambling keywords in the title. |
| 23 | 4008881886.cn | Chinese | Auto-generated company page with keyword-stuffed business description. |
| 24 | 431dd.com | Chinese | Adult video page. |
| 25 | 432149.com | Chinese | Web-novel chapter (actual narrative prose) on a gambling-branded domain. |

It took **7 records after the first page** (record #7, the UBC alumni profile) to reach a page we would call high quality, and even that page is wrapped in navigation boilerplate. Of the 26 records inspected (the first page plus 25 more), only about 2-3 contain substantial coherent prose, and 4 are adult content. This matches the motivation for the filtering pipeline.

## 2. HTML to text conversion (`extract_text`)

We ran `extract_text_from_html_bytes` (Resiliparse, with encoding detection fallback) on all 12,048 HTML responses in the sample WARC (8,105 non-HTML responses were skipped) and compared them with the WET text for the 11,931 URLs present in both files.

| Metric | Our Resiliparse extraction | Common Crawl WET |
| --- | --- | --- |
| Mean characters per page | 8,811 | 6,303 |
| Median characters per page | 3,646 | 3,309 |
| Pages where ours is longer | 75.7% | - |
| Exactly identical texts | 12 of 11,931 | - |
| Throughput | about 197-304 pages/s (single process) | - |

**Comparison.** The two outputs contain essentially the same content in the same order, and both keep navigation menus, footers and boilerplate. The differences are mostly formatting: our extraction keeps list bullets ("•") and more blank lines and whitespace, and on some pages it keeps text that WET drops (for example the company name in the logo alt text on the first page, and a "Logo keywords" placeholder on 021sakura.com). WET is more compact, and on the sakura page it kept the page title line (the page title, "Industry news - Storm platform") at the top, which our output did not show at the start. Neither extractor isolates the main content, so both still need boilerplate removal; this is what exact line deduplication later addresses. Our extraction is slightly more complete, while WET is slightly cleaner, so for downstream filtering the difference is small, and we built the training corpora from the WET text (as the assignment's filtering stage does).

## 3. Language identification (`language_identification`)

`identify_language` uses fastText `lid.176.bin` and returns the top label and its probability.

### (b) Downstream risks and mitigations

If language identification is wrong, the training set for a target language is contaminated with other languages, or useful target-language text is thrown away. A model trained this way may answer in the wrong language, mix languages, or perform poorly on under-represented languages or dialects; systematic errors on pages with little text, code, or mixed scripts can also bias which communities' content is kept. In a higher-stakes product we would audit samples per language and per domain, tune thresholds on a labeled validation set, combine the classifier with script detection and metadata (for example HTML `lang` attributes), route low-confidence cases to human review, and monitor deployed model outputs for language drift.

### (c) Manual audit of 20 random WARC-extracted pages

| # | URL (domain) | Prediction (score) | Manual label | Correct? |
| --- | --- | --- | --- | --- |
| 1 | dalayers.com | en (0.773) | English | yes |
| 2 | hairlando.de | de (0.929) | German | yes |
| 3 | gemmaab.se | es (0.958) | **Swedish** (casino-spam page on a Swedish jewelry site) | **no** |
| 4 | desentupidorasuprema.com.br | pt (0.979) | Portuguese | yes |
| 5 | hotelscombined.jp | ja (1.000) | Japanese | yes |
| 6 | singinglosos.ru | ru (0.976) | Russian | yes |
| 7 | florence-lee.co | en (0.550) | English with a Chinese artwork title | yes |
| 8 | baytownford.com | en (0.809) | English | yes |
| 9 | arts.bg.ac.rs | sr (0.986) | Serbian | yes |
| 10 | diversityjobboard.com | en (0.873) | English | yes |
| 11 | hawco.co.uk | en (0.530) | English (mostly navigation text) | yes |
| 12 | repository.rudn.ru | ru (0.884) | Russian | yes |
| 13 | aligarhdirectory.in | en (0.779) | English | yes |
| 14 | wordpress.org | en (0.614) | English | yes |
| 15 | balloonconnection.com | en (0.832) | English (spam-injected casino text) | yes |
| 16 | dug-software.de | de (0.981) | German | yes |
| 17 | a1appliance.com | en (0.897) | English | yes |
| 18 | landmarklofts.com | en (0.903) | English | yes |
| 19 | obidos.pt | pt (0.974) | Portuguese | yes |
| 20 | festival.cz | cs (0.964) | Czech | yes |

The classifier made **1 error in 20** (95% agreement): a Swedish page with injected Spanish casino keywords was labeled Spanish with high confidence (0.958). The English predictions were all correct, but several English pages dominated by menus, product codes or mixed-language titles received low confidence (0.53-0.61), so a high threshold discards real English pages.

**Language distribution over all 173,646 WET documents (top-1 label):** 127 languages appear. English 71,757 (41.3%), Russian 11,797, German 11,142, Japanese 10,085, Chinese 9,222, Spanish 8,710, French 8,522, Portuguese 4,725, Italian 4,466.

| English threshold | Documents kept | Fraction of all documents |
| --- | --- | --- |
| top-1 English, any score | 71,757 | 41.3% |
| p >= 0.5 | 66,275 | 38.2% |
| p >= 0.65 | 57,266 | 33.0% |
| p >= 0.7 | 51,557 | 29.7% |
| p >= 0.8 | 35,667 | 20.5% |
| p >= 0.9 | 14,504 | 8.4% |

**Threshold choice: English with p >= 0.65.** Inspection of borderline English predictions (for example a relocation testimonial at 0.529, a CSS reference page at 0.588, a WordPress support page at 0.614, and product pages at 0.658-0.671) showed they are genuinely English, while code documentation (0.357) and non-English pages are lower. A threshold of 0.65 keeps most English pages while dropping very uncertain ones; 0.7 (the value used by the course's English pre-filter) would discard about 5,700 more documents, many of them valid English pages with heavy boilerplate. The unfiltered baseline corpus is exactly this English subset: 57,266 documents, 91,004,126 GPT-2 tokens.

## 4. Personally identifiable information (`mask_pii`)

On the 57,266 English documents the three regex maskers made:

| Masker | Replacements | Documents with >= 1 replacement |
| --- | --- | --- |
| Emails | 23,025 | 13,287 (23.2%) |
| Phone numbers | 37,503 | 13,128 (22.9%) |
| IPv4 addresses | 1,369 | 308 (0.5%) |

Inside the final pipeline (after quality filtering) the counts were 3,289 emails, 4,333 phone numbers and 184 IP addresses.

### (d) Downstream problems and mitigations

Naive masking changes the text distribution: the model sees placeholder tokens that never appear at inference time, and it may learn to emit the placeholder or, conversely, lose the ability to produce correctly formatted contact details when that is appropriate (for example a company's public support address). Over-aggressive regexes also corrupt non-PII such as version numbers, product codes and dates, which harms tasks like code or technical QA. Mitigations: use placeholders that look like natural text or consistent special tokens and include them in the tokenizer, tune regexes with context (for example require separators or a leading "+" for phone numbers, and exclude dotted version strings preceded by "version"/"v"), apply masking only to personal rather than public business contacts if desired, and evaluate on held-out data before and after masking.

### (e) Audit of replacements (20 examples per type)

- **Emails:** essentially all inspected replacements were real email addresses, mostly organizational contacts on university, tendering, astronomy-circular and newspaper websites. One odd case, `info@ex.comclisteco.ie`, is a malformed address but still email-like. We found no clear email false positives in the sample. Note that many matches are public business contacts rather than private personal data.
- **Phone numbers:** most matches are real phone numbers, for example `(305) 793-4387`, `(956) 687-4782`, `833-324-9338` and `+1 (513) 725-2900`. **False negatives:** some non-US formats are missed or only partly masked. For example, the phone masker misses the UK number +44 20 3369 3369 and the Australian number +61 8 7200 0665 entirely, and it masks only part of 0044 (191) 208 2920, leaving the leading country prefix. The Australian number 0756150025 is masked only because it happens to contain ten digits. **False positives:** the regulatory identifier SCH Number 2025070581 is masked as a phone number, because the regex does not require separators or phone-related context.
- **IP addresses:** true positives include `66.147.242.85` (in an old mailing-list URL), `10.117.178.10` (a server footer) and `102.130.115.59` (a whois page). **False positives are common:** dotted version strings are matched, for example `Chrome/105.0.0.0`, "Fleet Register 1.2.0.1", "PR 7.0.0.0", "iTunes Version 12.0.1.26", "Icy Phoenix 2.2.0.105", "Release 4.0.1.51", "version 4.2.3.124", "NSX T 3.2.4.1", game version "1.1.1.0", and product reference numbers such as Omega "210.22.44.51.01.001" and "220.10.43.22.03.002". In the 20 sampled IP matches, the majority were version or product numbers rather than IP addresses. Also, dotted strings with more than four groups can be partially matched.

## 5. Harmful content (`harmful_content`)

We applied the Dolma Jigsaw fastText NSFW and toxic-speech classifiers to the 57,266 English documents.

| Classifier | Flagged (top-1) | p >= 0.8 | p >= 0.9 | p >= 0.95 |
| --- | --- | --- | --- | --- |
| NSFW | 135 (0.24%) | 100 | 82 | 71 |
| Toxic speech | 211 (0.37%) | 167 | 155 | 140 |

In the pipeline, 138 documents were removed by the harmful-content stage (flagged by either classifier with p >= 0.8) after Gopher filtering.

### (c) Downstream problems and mitigations

Removing pages classified as harmful also removes benign content that discusses sensitive topics, such as medical, legal, sex-education, news or reclamation-of-slurs contexts, and classifiers trained on Wikipedia talk-page comments can misfire on text unlike comments. This can make a model less able to discuss those topics and can disproportionately remove content by or about marginalized groups. Conversely, harmful pages that use obfuscated spelling survive. Mitigations: tune thresholds on a manually labeled sample, use the filters to down-weight rather than delete, add domain allow-lists for trusted educational or medical sources, combine classifiers with targeted rules, and evaluate the trained model for both toxicity and the ability to handle sensitive topics.

### (d) Manual audit

In 20 random English documents, all were labeled non-NSFW and non-toxic with scores above 0.97, and our own reading agreed for all 20 (agriculture videos, a parents' education association, horoscopes, real-estate listings, school news, budget tables, forums, and so on). Among the highest-scoring flagged documents, almost all were clearly adult pages, and both classifiers agreed with high confidence (typically >= 0.999). **Classifier errors:** two pages of children's jokes on `jokes.scoutlife.org` were labeled toxic with score 1.0 even though they are non-NSFW and innocuous, and a music page on DistroKid was flagged because of profanity in a song title. So the toxic-speech classifier has some false positives on pages containing the word "killer" or profanity in titles. **Threshold choice:** because flagged documents are rare (under 0.5%) and high-confidence flags are reliable, we drop documents flagged by either classifier with p >= 0.8, which removes confident harmful pages while limiting false positives.

## 6. Gopher quality rules (`gopher_quality_filters`)

Applied to the 57,266 English documents: **50,032 passed (87.4%)** and **7,234 failed (12.6%)**. Failure reasons (a document can fail several rules):

| Rule | Documents failing |
| --- | --- |
| Fewer than 50 words | 4,706 |
| More than 30% of lines ending in "..." | 2,123 |
| Fewer than 80% of words with an alphabetic character | 2,597 |
| Mean word length outside [3, 10] | 87 |
| More than 100,000 words | 4 |

### (b) Audit of 20 random English documents

18 of the 20 passed and 2 failed. Both failures were justified: a login page (21 words) and an "Account Suspended" hosting placeholder (16 words). However, many passing documents are not high quality: product listings (pants, box pads, car-wash pumps, furniture, rose plants), a casino-spam article injected into a political campaign site ("Rabona Casino Australia Bonus Codes 2025"), tag/archive pages, and a Romanian web-design page that the language filter accepted as English. The Gopher rules only catch structurally degenerate pages, not topical spam or boilerplate-heavy commercial pages, which motivates the learned quality classifier. Conversely, short but legitimate pages (for example brief news items) can be removed by the 50-word rule.

## 7. Quality classifier (`quality_classifier`)

### (a) Training

We trained a fastText supervised classifier (`train_quality_classifier`: 10 epochs, lr 0.5, word bigrams, dim 64) with labels `__label__wiki` and `__label__cc`:

- **Positives:** 12,000 English Wikipedia articles (at least 1,000 characters, passing the Gopher rules and English LID >= 0.65), sampled from the 156,289 articles in the shard.
- **Negatives:** 12,000 random Common Crawl WET documents (at least 200 characters, any language).
- 10,000 positives and 10,000 negatives for training; 2,000 + 2,000 held out for evaluation.

### (b) Held-out evaluation

| Threshold | Precision | Recall | F1 |
| --- | --- | --- | --- |
| 0.05 | 0.983 | 1.000 | 0.991 |
| 0.25 | 0.996 | 0.999 | 0.997 |
| 0.50 | 0.998 | 0.998 | **0.998** |
| 0.75 | 0.999 | 0.996 | 0.998 |
| 0.95 | 1.000 | 0.981 | 0.990 |

ROC AUC = 0.99998. The held-out task is easy because Wikipedia articles and random Common Crawl pages (often non-English or boilerplate) are very different, so these numbers overstate how well the classifier separates high- and low-quality *English* pages. `classify_quality` loads this trained model when `quality_classifier.bin` is present and otherwise falls back to the heuristic scorer in `cs336_data/quality.py`; the official `test_classify_quality` passes.

### Threshold calibration on Common Crawl

On the 49,894 English documents that survived Gopher and harmful-content filtering, the score distribution is extremely skewed: the median P(wiki) is 1.1e-5, the 85th percentile is 8.0e-4, the 90th is 3.8e-3, the 95th is 0.034, and the 99th is 0.69.

| Threshold | Documents kept | Retention |
| --- | --- | --- |
| 0.0 | 49,894 | 100.0% |
| **0.001** | **7,083** | **14.2%** |
| 0.002 | 5,946 | 11.9% |
| 0.005 | 4,589 | 9.2% |
| 0.01 | 3,724 | 7.5% |
| 0.05 | 2,159 | 4.3% |
| 0.1 | 1,651 | 3.3% |
| 0.2 | 1,219 | 2.4% |
| 0.5 | 699 | 1.4% |
| 0.9 | 259 | 0.5% |

The default threshold of 0.5 would keep only 699 documents (1.4%), too few for language-model training. We chose **0.001**, which keeps the top 14.2% of the surviving English documents (inside the 10-25% target band) and yields 16.6M tokens after deduplication. Because the classifier ranks pages, a threshold of 0.001 is a rank cutoff at roughly the 86th percentile, not a sign that low-quality pages pass: documents below it have scores orders of magnitude smaller.

**Top-scored pages** include a family-tree genealogy page, a historic-register entry (Enchanted Valley Chalet), and surname-reference pages, which are reference-like, but also templated pages such as Old School RuneScape world-server lists, a job posting and stock-ratio tables, so a high score does not guarantee prose quality. **Bottom-scored pages** are registration forms, adult pay-per-view pages, real-estate listings, "please wait while your request is being verified" bot-check pages, pages leaking PHP errors, and forum posts, which matches low quality.

![Quality classifier](results/quality_classifier.png)

## 8. Deduplication

### Exact line deduplication

Applied to the 7,083 quality-filtered documents (one file per document):

| Metric | Value |
| --- | --- |
| Lines before / after | 1,288,601 / 629,256 |
| Line retention | 48.8% |
| Bytes before / after | 88,988,853 / 71,215,747 |
| Byte retention | 80.0% |
| Documents left with fewer than 20 words (dropped) | 89 |
| Documents after this stage | 6,994 |
| Throughput | 822 documents/s (8.6 s) |

Exact line deduplication removes about half of all lines, which are repeated menus, cookie banners and footers, while keeping 80% of bytes, so the removed lines are short boilerplate lines.

### MinHash + LSH fuzzy document deduplication

Parameters: 128 hashes, 16 bands, 5-word n-grams, Jaccard threshold 0.8, with the RefinedWeb-style normalization (NFD, accent removal, lowercasing, punctuation removal, whitespace normalization).

| Metric | Value |
| --- | --- |
| Input documents | 6,994 |
| Kept / removed | 6,973 / 21 |
| Document retention | 99.7% |
| Byte retention | 99.5% |
| Throughput | 17.0 documents/s (411.7 s) |

The removed documents are dominated by templated local-service doorway pages (for example "Heating And Plumbing Services Near Tarzana", "Air Conditioner Cost Rebates", "Ductless Split Heat Pump Remotes" from the same "Genie Air Conditioning and Heating" template), plus near-duplicate KQED pages. For reference, the unfiltered English corpus contains 2,809 exact duplicate documents (identical normalized text), so document-level duplication is more common before quality filtering.

![Deduplication impact](results/deduplication_impact.png)

## 9. Full filtering pipeline, funnel and throughput (`filter_data`)

Pipeline order: raw CC WET text -> language ID -> Gopher rules -> NSFW/toxic -> quality classifier -> PII masking -> exact line deduplication -> MinHash/LSH deduplication.

| Stage | Documents | Bytes | % of raw docs | Stage time (s) |
| --- | --- | --- | --- | --- |
| Raw CC WET documents (CC text extraction) | 173,646 | 1,484,555,122 | 100.0% | 31.7 (load) |
| Language ID: English, p >= 0.65 | 57,266 | 358,689,832 | 33.0% | 201.4 |
| Gopher quality rules | 50,032 | 335,215,748 | 28.8% | 38.0 |
| NSFW/toxic filter (drop if flagged, p >= 0.8) | 49,894 | 334,578,215 | 28.7% | 59.2 |
| Quality classifier (P(wiki) >= 0.001) | 7,083 | 88,971,379 | 4.1% | 36.8 |
| PII masking (rewrites only) | 7,083 | 88,988,853 | 4.1% | 19.9 |
| Exact line deduplication (drop docs < 20 words) | 6,994 | 71,213,411 | 4.0% | 8.6 |
| MinHash + LSH deduplication | 6,973 | 70,874,662 | 4.0% | 411.7 |

Discarded documents by stage: language ID 116,380; Gopher rules 7,234; NSFW/toxic 138; quality classifier 42,811; exact line dedup 89; MinHash 21.

![Filtering funnel](results/filtering_funnel.png)

**Tokenized datasets** (GPT-2 BPE via `tiktoken`, `<|endoftext|>` after each document, `uint16`):

| Corpus | Documents | GPT-2 tokens |
| --- | --- | --- |
| Unfiltered English baseline (English, p >= 0.65) | 57,266 | 91,004,126 |
| Filtered + deduplicated pipeline output | 6,973 | 16,552,729 |
| Paloma C4 100 domains validation | - | 9,761,402 |

### (b) Runtime

The full pipeline over 9 WET files (173,646 documents, 1.48 GB of text) took **1,121 seconds (18.7 minutes)** on a single Modal CPU container (8 CPUs requested, single-process Python), about 155 documents/s. MinHash signature computation is the slowest stage (412 s), followed by language identification (201 s). Linearly extrapolating to the 2,500 WET files of the assignment (about 278x more files) gives roughly 87 hours on one such container; with about 64 parallel containers this would be about 1.4 hours. A full Common Crawl monthly crawl has on the order of 90,000-100,000 WET files, roughly 36-40x the assignment subset, so it would take on the order of 3,000+ container-hours, i.e. roughly two days on a 64-container fleet, before accounting for the quadratic parts of MinHash candidate verification.

## 10. Inspecting the filtered data (`inspect_filtered_data`)

### (a) Five random documents from the final filtered corpus

1. **Indian Express, "Lokpal can't function fully..."** (q = 0.0057, 10,021 chars). A real news article with attributed quotes and coherent prose. Suitable for language modeling and close to C4 news content.
2. **PymeMad Nacional / CMPC alliance news** (q = 0.0709). An English press release from a Chilean timber-industry association, with genuine prose but menu boilerplate. Suitable.
3. **Obrasso music shop, "Hymn To The Fallen" sheet music** (q = 0.0537). Mostly product description and shop navigation, partly German boilerplate. Marginally suitable.
4. **casinocrownjackpot.co.uk, "Unprecedented Jackpots..."** (q = 0.0105, 13,072 chars). Casino SEO spam written in fluent English. Fluent but undesirable; it shows the classifier rewards fluent prose even when the topic is spam.
5. **Proship design bureau, cement silo project** (q = 0.0013, 853 chars). A short technical product description with some Russian menu text. Marginally suitable.

Three of the five are good language-modeling text, and two are commercial or spam pages that survived because they contain fluent English.

### (b) Five discarded or modified documents

1. **meganerd.it Oscar 2026 guide** - removed by language ID (Italian). Justified for an English corpus.
2. **vicdilorenzo.com portfolio, "Avon New Mascara"** - removed by the quality classifier (P(wiki) about 0.000). The page has a short legitimate project description but is mostly navigation; removal is defensible but loses some usable prose.
3. **gettr.com share page** - removed by Gopher rules (fewer than 50 words: browser-unsupported notice). Justified.
4. **lustysextube.com tag page** - removed by the NSFW/toxic filter. Justified.
5. **heatingandplumbingservices.us "Near Tarzana"** - removed by MinHash as a near-duplicate of other doorway pages from the same template. Justified.

### (c) Iterations

We iterated on the quality threshold: the default 0.5 kept only 699 documents (about 1.4%, roughly 3M tokens), 0.05 kept 2,159 (6.6M tokens after deduplication), and the calibrated 0.001 kept 7,083 documents (16.6M tokens after deduplication). We kept 0.001 for training. We also dropped documents left with fewer than 20 words after exact line deduplication.

## 11. Tokenization (`tokenize_data`)

`experiments/modal_pipeline.py` tokenizes each corpus with the GPT-2 tokenizer, appends `<|endoftext|>` after every document, and serializes `uint16` arrays with `ndarray.tofile`, matching `scripts/train.py`. The filtered dataset contains **16,552,729 tokens**; the unfiltered English baseline contains **91,004,126 tokens**.

## 12. Language model comparison (`train_model`)

We trained two models from scratch with `experiments/modal_train_lm.py`: one on the **unfiltered English baseline** (57,266 documents, 91,004,126 tokens) and one on the **filtered and deduplicated corpus** (6,973 documents, 16,552,729 tokens). Both used the `cs336_basics` Transformer with GPT-2-small-like dimensions (12 layers, d_model 768, 12 attention heads, SwiGLU d_ff 2048, context length 512, GPT-2 vocabulary). The input embedding and output head are not tied, giving **162,148,608 parameters** per model.

Both runs started from the same seed (0) and therefore the same initial validation loss. Each run used 1,536 optimizer steps with a batch of 64 sequences x 512 tokens = 32,768 tokens, for **50,331,648 training tokens** per run. Each batch was split into four micro-batches of 16 sequences for gradient accumulation. We used bfloat16 autocast, `torch.compile`, and AdamW (betas 0.9 and 0.95, weight decay 0.1, gradient clipping at 1.0). The learning rate warmed up for 3% of training to 6e-4 and then followed a cosine decay to 6e-5. The two runs trained in parallel, each on its own NVIDIA A100-SXM4-40GB, and each took about 500 seconds (about 100,700 tokens/s).

**Evaluation.** Every 128 optimizer steps (4.19M tokens), we measured cross-entropy on the same fixed set of 512 windows (262,144 tokens) sampled from the **Paloma C4 100 domains** validation set (9,761,402 tokens in total). No Paloma data was added to either training corpus. Results were saved to the Modal volume after every evaluation.

![Paloma validation loss and perplexity for filtered and unfiltered training data](results/lm_filtered_vs_unfiltered.png)

| Step | Training tokens | Unfiltered loss | Unfiltered perplexity | Filtered loss | Filtered perplexity | Loss difference (filtered - unfiltered) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.00M | 10.8424 | 51,144.03 | 10.8424 | 51,144.03 | +0.0000 |
| 128 | 4.19M | 6.6980 | 810.80 | 6.5831 | 722.81 | -0.1149 |
| 256 | 8.39M | 6.1793 | 482.66 | 6.0498 | 424.03 | -0.1295 |
| 384 | 12.58M | 5.8756 | 356.23 | 5.7623 | 318.09 | -0.1132 |
| 512 | 16.78M | 5.6563 | 286.08 | 5.5609 | 260.07 | -0.0953 |
| 640 | 20.97M | 5.4860 | 241.28 | 5.4165 | 225.08 | -0.0695 |
| 768 | 25.17M | 5.3537 | 211.39 | 5.3190 | 204.18 | -0.0347 |
| 896 | 29.36M | 5.2551 | 191.53 | 5.2272 | 186.27 | -0.0278 |
| 1,024 | 33.55M | 5.1703 | 175.97 | 5.1693 | 175.79 | -0.0010 |
| 1,152 | 37.75M | 5.1166 | 166.77 | 5.1277 | 168.63 | +0.0111 |
| 1,280 | 41.94M | 5.0745 | 159.89 | 5.0967 | 163.49 | +0.0223 |
| 1,408 | 46.14M | 5.0448 | 155.22 | 5.0811 | 160.95 | +0.0362 |
| 1,536 | 50.33M | 5.0257 | 152.28 | 5.0703 | 159.23 | +0.0446 |

**Final results.** Both models reached their best validation loss at the final step. The unfiltered baseline finished with validation loss **5.0257** and perplexity **152.28**. The filtered model finished with validation loss **5.0703** and perplexity **159.23**. At the end of training, the filtered model is therefore worse by 0.0446 nats, or 6.95 perplexity points (4.6% higher perplexity).

**Curve progression.** Filtering helped early in training. From step 128 through step 1,024, the filtered model had lower validation loss at every evaluation. The largest gap was at step 256 (8.39M tokens): 6.0498 for filtered versus 6.1793 for unfiltered, a difference of 0.1295 nats (perplexity 424.03 versus 482.66). The advantage shrank steadily afterward, reached only 0.0010 nats at step 1,024 (33.55M tokens), and reversed from step 1,152 onward. The validation loss of both models continued to decrease at every evaluation point.

**Interpretation.** This scaled-down experiment does **not** show a final improvement from filtering on Paloma C4 100 domains. The filtered corpus is 5.5 times smaller than the baseline corpus. In 50.33M tokens the baseline saw only 0.55 passes over its data, whereas the filtered model saw 3.04 passes. Repeated exposure and reduced diversity are plausible reasons why the early advantage disappeared, although we did not run an ablation that isolates those causes. Other possible factors are that the Wikipedia-trained quality classifier prefers encyclopedic text, which differs from many C4 web pages, and that exact line deduplication removes every repeated line, including useful sentences that happen to occur twice. The inspected samples also showed that some casino spam survived filtering and that some reasonable web prose was discarded. Because we trained only one seed per corpus, this comparison does not measure variation across seeds.

For a larger run, a better trade-off would likely be to process more Common Crawl files so that the filtered corpus contains more unique tokens, or to use a less aggressive quality threshold and measure the effect on unique-token count. We would also consider removing only lines repeated across several documents, and deduplicating the baseline corpus as well to separate the effect of deduplication from the effect of quality filtering.

**Earlier interrupted attempt.** A first A10G attempt was cancelled at step 10,000 of 12,000 during the unfiltered run, before the filtered run started, and no checkpoint or result file was saved from it. The results above come entirely from the completed parallel A100 runs.

## 13. Reproduction

```bash
cd assignment4
modal run experiments/modal_download.py            # downloads CC, classifiers, Paloma, Wikipedia to volume cs336-a4-data
modal run --detach experiments/modal_pipeline.py   # filtering pipeline, quality classifier, dedup, tokenization
modal run --detach experiments/modal_train_lm.py   # matched LM training on two A100-40GB GPUs
# download results/lm_training_<corpus>.json from the volume into results/
uv run python experiments/merge_lm_results.py
uv run --with matplotlib python experiments/plot_results.py
uv run pytest -v
```

## 14. Verification and Modal cost

`uv run pytest -v` passed all 21 official Assignment 4 tests, and no official test files were modified. `ruff check experiments` passes on the experiment scripts.

Modal billing attributes **$2.5697** in total to Assignment 4 apps, including **$0.7187** for the final parallel A100 training run. This is under the $5.00 budget for this assignment.
