# 1,000 people who don't exist, on Metal. `make` downloads Google's GNM Head once (57 MB), builds and opens the window.
CXX ?= clang++
CXXFLAGS := -std=c++20 -O2 -fobjc-arc -Wall -Wextra
LDLIBS := -framework AppKit -framework Metal -framework MetalKit -framework QuartzCore -lz
PYTHON ?= python3
HEAD := https://huggingface.co/google/gnm-v4/resolve/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0
SAMPLERS := https://raw.githubusercontent.com/google/GNM/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/shape/data/semantic_sampler
DATA := data/gnm_head.npz data/identity_decoder_model.npz data/expression_decoder_model.npz

.PHONY: run check clean
run: build/people $(DATA)
	./build/people $(FLAGS)

build/people: people.mm gnm.hpp hair.hpp | build
	$(CXX) $(CXXFLAGS) $< $(LDLIBS) -o $@

build data:
	mkdir -p $@

# Nothing is used until its checksum matches.
data/gnm_head.npz: | data
	curl -fL --progress-bar $(HEAD)/$(@F) -o $@.part
	grep '$(@F)' checksums.txt | sed 's/$$/.part/' | shasum -a 256 -c -
	mv $@.part $@
data/%.npz: | data
	curl -fL --progress-bar $(SAMPLERS)/$(@F) -o $@.part
	grep '$(@F)' checksums.txt | sed 's/$$/.part/' | shasum -a 256 -c -
	mv $@.part $@

# Compare every point of six random faces with Google's own code. GNM is a checkout of github.com/google/GNM.
check: build/people $(DATA)
	$(PYTHON) check_gnm.py $(GNM)

clean:
	rm -rf build
