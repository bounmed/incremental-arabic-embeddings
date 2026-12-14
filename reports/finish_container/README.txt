Computed 18 Nov 2026 in a cloud container (gensim 4.4.0, numpy 2.5.3, workers=1) from the
staged build/lexicon.noshakl.txt, build/increment_{1,2,3}.txt and models/lexicon.noshakl.cbow.model.
The union corpus rebuilt there has the same SHA-256 as build/lexicon_plus_news.noshakl.txt, the
per-increment chain reproduced the J@10 values of models/*.v{2,3,4}.model.manifest.json exactly,
and the retrained model has the same 172,927 types.
bash scripts/finish_paper.sh recomputes all of this locally into reports/finish/.
