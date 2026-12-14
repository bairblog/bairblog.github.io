# BAIR conference planning audit — December 14, 2026

## Scope and limitations

The current [BAIR faculty roster](https://bair.berkeley.edu/people/faculty.html) contains 93 records, retrieved from the public Firestore collection used by the page. All 93 were screened. 89 roster-linked homepages loaded; four failed, and alternative public sources were found for those four. A loaded homepage is not necessarily a complete publication bibliography.

51 roster names were matched to [CSrankings’ DBLP-derived author counts](https://github.com/emeryberger/CSrankings/blob/gh-pages/generated-author-info.csv), including manually resolved name variants. The other 42 are not zero-publication faculty: they are missing from this dataset/name mapping. Use 2022–2025 to avoid partially indexed 2026. Counts below are faculty–paper credits, NOT unique papers; coauthored work can count once for each matched faculty member. This measures the current roster’s publication histories, not affiliation at publication time. CSrankings covers a selected venue set; absent venues such as CoRL, AISTATS, COLT and CDC must not be interpreted as low-volume. This is not a definitive ranking of all 93 faculty or an A* ranking audit.

## Measured venue frequency in the covered subset

| Venue | Faculty–paper credits, 2022–2025 | Distinct matched faculty |
|---|---:|---:|
| NeurIPS | 272 | 33 |
| ICML | 215 | 32 |
| ICLR | 200 | 28 |
| CVPR | 115 | 19 |
| ICRA | 85 | 14 |
| IROS | 47 | 14 |
| ECCV | 32 | 10 |
| EMNLP | 29 | 13 |
| ICCV | 29 | 10 |
| RSS | 28 | 5 |
| AAAI | 21 | 16 |
| CHI | 20 | 6 |

## Acceptance-complete screen

- **AAAI 2027:** main technical track final notification November 30, 2026; conference February 16–23, 2027. Strongest immediate broad-AI candidate, but a complete official accepted-paper roster was not located in this audit. Do not claim complete Berkeley coverage yet. [Official conference page](https://aaai.org/conference/aaai/aaai-27/).
- **WACV 2027:** official accepted list available. Matching all roster names plus the resolved bibliography aliases produced one exact-name candidate (Narges Norouzi); this requires affiliation/identity confirmation and is not a confirmed BAIR paper count. [Accepted papers](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers).
- **ITCS 2027:** accepted list public; Berkeley host and Berkeley authors present, but no exact-name matches to the 93-person BAIR roster or resolved aliases in this pass. Do not conflate Berkeley theory with BAIR membership. [Accepted papers](https://itcs-conf.org/itcs27/itcs2027-accepted.html).
- **POPL 2027:** accepted list public; no exact-name matches to the roster/aliases in this pass. [Program](https://conf.researchr.org/track/POPL-2027/POPL-2027-popl-research-papers).
- **SODA 2027:** official accepted list available; faculty matching incomplete because direct download returned HTTP 403. Web-source spot checks did not establish a BAIR contribution. Not recommended as a BAIR roundup without further matching. [Accepted papers](https://www.siam.org/conferences-events/siam-conferences/soda27/program/accepted-papers/).
- **Not ready as of December 14:** ICLR final decisions December 16, 2026; AAMAS December 21; AISTATS January 20, 2027; ICRA January 31; CVPR February 25. ICML and ACL are later still. These cannot be advertised as acceptance-complete now.

The homepage text scan is only a discovery aid: conference names can occur in service records, references and talks, not only publications. For example, Amanda Coston’s AAAI 2027 mention is committee service, not an accepted paper. It was not counted as an acceptance.

## Faculty coverage log

“Indexed” means a name match in the selected CSrankings dataset, not complete publication coverage. Venue hints below are homepage/publication-page mentions, not paper counts.

| Faculty | Public page | Indexed name | Venue hints |
|---|---|---|---|
| Adam Yala | [loaded](https://www.adamyala.org/) | not matched | EMNLP |
| Aditi Krishnapriyan | [loaded](https://a1k12.github.io/) | not matched | ICLR, NeurIPS, ICML, AISTATS |
| Ahmed Alaa | [loaded](https://vcresearch.berkeley.edu/faculty/ahmed-alaa) | not matched | NeurIPS, ICML, ICLR |
| Alane Suhr | [loaded](https://www.alanesuhr.com/) | Alane Suhr | ICML, ACL, EMNLP, NeurIPS, CVPR |
| Alberto Sangiovanni-Vincentelli | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/sangiovanni-vicentelli.html) | Alberto L. Sangiovanni-Vincentelli | ACC, CHI |
| Alex Dimakis | [loaded](https://people.eecs.berkeley.edu/~alexdimakis/) | Alexandros G. Dimakis | NeurIPS, ICML, ICLR, AISTATS, CVPR |
| Alexandre Bayen | [failed; alternate source located](http://bayen.eecs.berkeley.edu/) | Alexandre M. Bayen |  |
| Alison Gopnik | [loaded](http://psychology.berkeley.edu/people/alison-gopnik) | not matched |  |
| Alyosha Efros | [loaded](https://people.eecs.berkeley.edu/~efros/) | Alexei A. Efros | CVPR, ECCV, ICCV, NeurIPS, ICLR |
| Amanda Coston | [loaded](https://mandycoston.github.io/) | not matched | NeurIPS, ICML, ICLR, AAAI, IJCAI |
| Anant Sahai | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/sahai.html) | Anant Sahai | CDC, ICML, ACC |
| Anca Dragan | [loaded](https://people.eecs.berkeley.edu/~anca/) | not matched | RSS, NeurIPS, ICLR, IROS, CoRL |
| Angjoo Kanazawa | [loaded](https://people.eecs.berkeley.edu/~kanazawa/) | Angjoo Kanazawa | CVPR, ICCV, ECCV, CoRL, NeurIPS |
| Anil Aswani | [loaded](https://aswani.ieor.berkeley.edu/) | not matched |  |
| Avideh Zakhor | [loaded](http://www-video.eecs.berkeley.edu/~avz/) | not matched | CVPR, IROS, ICRA, WACV, ECCV |
| Ben Recht | [loaded](http://simons.berkeley.edu/people/benjamin-recht) | Benjamin Recht |  |
| Bin Yu | [loaded](https://www.stat.berkeley.edu/~binyu/) | Bin Yu 0001 | ICML, ICLR, NeurIPS, AISTATS, AAAI |
| Björn Hartmann | [loaded](http://people.eecs.berkeley.edu/~bjoern/) | Björn Hartmann | CHI, CSCW |
| Bruno Olshausen | [failed; alternate source located](http://redwood.berkeley.edu/bruno/) | not matched |  |
| Christian Borgs | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/borgs.html) | not matched |  |
| Claire Tomlin | [loaded](http://www.eecs.berkeley.edu/~tomlin/) | Claire J. Tomlin | AAAI, IROS |
| Dan Klein | [loaded](http://www.cs.berkeley.edu/~klein/) | not matched | ACL, EMNLP, NAACL, ICML, AAAI |
| David Bamman | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/dbamman.html) | David Bamman |  |
| David Wagner | [loaded](http://people.eecs.berkeley.edu/~daw/) | David A. Wagner 0001 | ICML, ICLR, CHI, NeurIPS, ICCV |
| Dawn Song | [loaded](https://people.eecs.berkeley.edu/~dawnsong/) | Dawn Song |  |
| Doris Tsao | [loaded](https://vcresearch.berkeley.edu/faculty/doris-tsao) | not matched |  |
| Emma Pierson | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/emmapierson.html) | Emma Pierson | AISTATS, SODA |
| Francesco Borrelli | [loaded](https://me.berkeley.edu/people/francesco-borrelli/) | not matched |  |
| Gireeja Ranade | [loaded](https://people.eecs.berkeley.edu/~gireeja/) | not matched |  |
| Giuseppe Loianno | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/loiannog.html) | not matched |  |
| Gopala Anumanchipalli | [loaded](https://profiles.ucsf.edu/gopalakrishna.anumanchipalli) | not matched |  |
| Grace Gu | [loaded](https://gu.berkeley.edu/people/grace-x-gu/) | not matched |  |
| Hannah Stuart | [loaded](https://www.me.berkeley.edu/people/faculty/hannah-stuart) | not matched | IROS |
| Igor Mordatch | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/mordatch.html) | not matched |  |
| Ion Stoica | [loaded](https://people.eecs.berkeley.edu/~istoica/) | Ion Stoica |  |
| Irene Chen | [loaded](https://irenechen.net/) | Irene Y. Chen | NeurIPS, ICML, AAAI |
| Jack Gallant | [loaded](http://psychology.berkeley.edu/people/jack-l-gallant) | not matched |  |
| Jacob Steinhardt | [loaded](https://cs.stanford.edu/~jsteinhardt/) | Jacob Steinhardt | ICML, AISTATS, COLT, STOC, ICLR |
| Jason Lee | [loaded](https://jasondlee88.github.io/) | Jason D. Lee | NeurIPS, ICML, ICLR, COLT, AISTATS |
| Jennifer Chayes | [loaded](https://data.berkeley.edu/people/jennifer-chayes) | Jennifer T. Chayes |  |
| Jennifer Listgarten | [loaded](http://www.jennifer.listgarten.com/) | Jennifer Listgarten | NeurIPS, ICML, ICLR, UAI, SODA |
| Jerome A. Feldman | [loaded](https://www.eecs.berkeley.edu/Faculty/Homepages/feldman.html) | not matched | AAAI, SODA, CSCW |
| Jiantao Jiao | [loaded](https://people.eecs.berkeley.edu/~jiantao/) | Jiantao Jiao | NeurIPS, ICML, ICLR |
| Jingfeng Wu | [loaded](https://uuujf.github.io/) | not matched | NeurIPS, ICML, ICLR, COLT, AISTATS |
| Jitendra Malik | [loaded](http://www.cs.berkeley.edu/~malik/) | Jitendra Malik |  |
| John Canny | [loaded](http://www.cs.berkeley.edu/~jfc/) | John F. Canny | SODA, CHI |
| John DeNero | [loaded](http://www.denero.org/) | not matched | ACL, NAACL, EMNLP, AAAI |
| Joseph Gonzalez | [loaded](http://www.eecs.berkeley.edu/~jegonzal/) | Joseph Gonzalez 0001 | ICML, ICLR, EMNLP, MLSys, NeurIPS |
| Josh Bloom | [loaded](https://astro.berkeley.edu/people/josh-bloom/) | not matched |  |
| Kannan Ramchandran | [loaded](https://people.eecs.berkeley.edu/~kannanr/) | Kannan Ramchandran |  |
| Ken Goldberg | [loaded](http://goldberg.berkeley.edu/) | Kenneth Y. Goldberg | ICRA, CoRL, IROS, RSS, ICML |
| Koushil Sreenath | [loaded](https://www.me.berkeley.edu/people/faculty/koushil-sreenath) | not matched | RSS |
| Kurt Keutzer | [loaded](http://www.eecs.berkeley.edu/~keutzer/) | not matched |  |
| Laura Waller | [loaded](http://www.eecs.berkeley.edu/Faculty/Homepages/waller.html) | Laura Waller |  |
| Laurent El Ghaoui | [loaded](http://www.eecs.berkeley.edu/~elghaoui/) | Laurent El Ghaoui | AISTATS, CDC |
| Lijie Chen | [loaded](https://chen-lijie.github.io/index.html) | not matched | FOCS, STOC, ITCS, ACC, COLT |
| Mark Mueller | [loaded](https://www.me.berkeley.edu/people/faculty/mark-mueller) | not matched |  |
| Marti A. Hearst | [loaded](http://people.ischool.berkeley.edu/~hearst/) | Marti A. Hearst | CHI, ACL, NAACL, EMNLP, AAAI |
| Martin Wainwright | [failed; alternate source located](https://www.eecs.berkeley.edu/~wainwrig/) | Martin J. Wainwright |  |
| Masayoshi Tomizuka | [loaded](https://me.berkeley.edu/people/masayoshi-tomizuka/) | not matched |  |
| Matei Zaharia | [loaded](https://people.eecs.berkeley.edu/~matei/) | Matei Zaharia | NeurIPS, ICLR, MLSys, ICML, NSDI |
| Michael Deweese | [loaded](http://physics.berkeley.edu/people/faculty/michael-deweese) | not matched |  |
| Michael I. Jordan | [loaded](http://www.cs.berkeley.edu/~jordan/) | Michael I. Jordan | ICML, NeurIPS, AISTATS, COLT, UAI |
| Michael Lustig | [loaded](https://people.eecs.berkeley.edu/~mlustig/) | Michael Lustig |  |
| Michael Mahoney | [loaded](https://www.stat.berkeley.edu/~mmahoney/) | not matched | NeurIPS, ICML, ICLR, AISTATS, SODA |
| Murat Arcak | [loaded](https://people.eecs.berkeley.edu/~arcak/) | Murat Arcak | CDC, ACC, NeurIPS, AAAI |
| Narges Norouzi | [loaded](https://nargesnorouzi.me/) | not matched | SODA |
| Negar Mehr | [loaded](https://negarmehr.com/) | not matched | ACC, CDC, RSS, ICRA, IROS |
| Nelson Morgan | [loaded](https://www.eecs.berkeley.edu/Faculty/Homepages/morgan.html) | not matched | AAAI |
| Nika Haghtalab | [loaded](https://people.eecs.berkeley.edu/~nika/) | Nika Haghtalab | NeurIPS, ICML, ICLR, ACL, COLT |
| Nilah Ioannidis | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/nilah.html) | Nilah Ioannidis |  |
| Niloufar Salehi | [loaded](https://niloufar.org/) | Niloufar Salehi | CSCW, CHI, EMNLP, AAAI |
| Peter Bartlett | [loaded](http://www.stat.berkeley.edu/~bartlett/) | not matched | ICML, AAAI, AISTATS, NeurIPS, ICLR |
| Pieter Abbeel | [loaded](http://www.cs.berkeley.edu/~pabbeel/) | Pieter Abbeel |  |
| Prabal Dutta | [loaded](https://people.eecs.berkeley.edu/~prabal/) | Prabal Dutta | CHI, NSDI, SOSP, ICML, AAAI |
| Priya Moorjani | [loaded](https://vcresearch.berkeley.edu/faculty/priya-moorjani) | not matched |  |
| Ren Ng | [loaded](http://www.eecs.berkeley.edu/Faculty/Homepages/yirenng.html) | Ren Ng | CVPR, ECCV, NeurIPS, ICCV |
| Roberto Horowitz | [loaded](https://me.berkeley.edu/people/roberto-horowitz/) | not matched |  |
| Ron Fearing | [loaded](http://robotics.eecs.berkeley.edu/~ronf/) | not matched |  |
| Ruzena Bajcsy | [loaded](http://www.eecs.berkeley.edu/~bajcsy/) | not matched | IROS, CHI |
| Sandya Subramanian | [loaded](https://vcresearch.berkeley.edu/faculty/sandya-subramanian) | not matched |  |
| Sanjit Seshia | [loaded](https://people.eecs.berkeley.edu/~sseshia/) | Sanjit A. Seshia | AAAI, CDC, NeurIPS, ACC, RSS |
| Sergey Levine | [loaded](http://eecs.berkeley.edu/~svlevine) | Sergey Levine | NeurIPS |
| Serina Chang | [loaded](https://serinachang5.github.io/) | Serina Chang | ACL, NeurIPS, ICLR, ICML, AAAI |
| Sewon Min | [loaded](https://www.sewonmin.com/) | Sewon Min | AAAI, ACL |
| Shankar Sastry | [loaded](http://robotics.eecs.berkeley.edu/~sastry/) | S. Shankar Sastry |  |
| Song Mei | [loaded](https://www.stat.berkeley.edu/~songmei/) | not matched |  |
| Stella Yu | [loaded](https://www2.eecs.berkeley.edu/Faculty/Homepages/stellayu.html) | Stella X. Yu |  |
| Stuart Russell | [loaded](https://www.cs.berkeley.edu/~russell/) | Stuart Russell 0001 | NeurIPS, AAAI, ICML, IJCAI, UAI |
| Trevor Darrell | [loaded](http://www.eecs.berkeley.edu/~trevor/) | Trevor Darrell | CVPR, ICCV, ECCV, CHI, ICML |
| Yi Ma | [failed; alternate source located](http://yima.csl.illinois.edu/) | Yi Ma 0001 |  |
| Yun S. Song | [loaded](https://statistics.berkeley.edu/people/yun-s-song) | Yun S. Song |  |
| Zeyu Zheng | [loaded](https://zheng80.github.io/) | not matched | NeurIPS, ICML, AISTATS |

Alternative sources for failed roster links: [Wainwright publications](https://wainwrigwork.github.io/bib/martin_papers_by_year.html), [Yi Ma](https://people.eecs.berkeley.edu/~yima/), [Bayen publications](https://its.berkeley.edu/people/alexandre-bayen), [Olshausen papers](https://www.rctn.org/bruno/papers/).
