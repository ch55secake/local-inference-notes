# Sources and terms

## English draft index

The two files called `freq.json` in the experiment contain only ranked token IDs. They are adaptations of [wordfreq 3.1.1 by Robyn Speer](https://github.com/rspeer/wordfreq#license), distributed here under [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The index builder uses the English frequency order, expands spacing and case variants, splits each form into Qwen tokenizer pieces, sums weighted inverse ranks and adds a prior favouring smaller IDs. It includes the first 4,096 IDs and cuts the ranking to the stated size. The runtime sorts its selection numerically before gathering rows. No source word lists, checkpoint tensors or individual tweets are included.

The upstream [license and citation notes](https://github.com/rspeer/wordfreq#license) credit the following sources.

* [Google Books Ngram Viewer](https://books.google.com/ngrams) and [Google Books Syntactic Ngrams](https://commondatastorage.googleapis.com/books/syntactic-ngrams/index.html)
* The [Leeds Internet Corpus](http://corpus.leeds.ac.uk/list.html) from the University of Leeds Centre for Translation Studies, [Wikipedia](https://www.wikipedia.org/) and [ParaCrawl](https://paracrawl.eu/)
* [OPUS OpenSubtitles 2018](https://opus.nlpl.eu/OpenSubtitles.php), from [OpenSubtitles](https://www.opensubtitles.org/)
* The freely available [SUBTLEX subtitle frequency lists](https://crr.ugent.be/programs-data/subtitle-frequencies) by Marc Brysbaert and colleagues, including SUBTLEX-US, SUBTLEX-UK, SUBTLEX-CH, SUBTLEX-DE and SUBTLEX-NL
* Aggregate Twitter statistics collected by the wordfreq project

The share-alike terms above concern the derived token index. Model weights and dependencies remain subject to their respective upstream terms.

## Inference

* The local checkpoints come from [cyankiwi's Qwen3.5-4B AWQ](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit) and [9B AWQ](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit). See `models.json` in the replay bundle for revisions. The `--write` sampling settings come from the [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B#best-practices).
* The plugin targets the local [vLLM](https://github.com/vllm-project/vllm) 0.36.0 interfaces. It uses the runtime's implementations of [block verification](https://arxiv.org/abs/2403.10444) and [FLy](https://arxiv.org/abs/2511.22972). The custom vocabulary selection and output projection are local experiments.
* `libraries.json` lists file offsets and sizes observed on the test installation. It includes no library contents, process addresses or user input.
