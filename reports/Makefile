# Build the documented report. Default: variant-2-columns only.
# Usage: make -C reports
#        make -C reports tables
#        make -C reports all
# Inactive layout shells: templates/layout-variants/ (make templates — not default)

LATEX ?= /Library/TeX/texbin/pdflatex
LATEXFLAGS ?= -interaction=nonstopmode -halt-on-error -file-line-error
PYTHON ?= ../.venv/bin/python

VARIANTS := variant-2-columns
DEFAULT := variant-2-columns
TEMPLATE_VARIANTS := variant-1-balanced variant-3-spacious variant-4-editorial variant-5-annotated
TEMPLATE_DIR := templates/layout-variants

.PHONY: all tables clean $(VARIANTS) default templates

default: $(DEFAULT).pdf

all: tables $(addsuffix .pdf,$(VARIANTS))

# Inactive shells only — not part of default/all. Does not rebuild archived PDFs.
templates:
	@echo "Inactive layout shells in $(TEMPLATE_DIR)/ (not built by default):"
	@for v in $(TEMPLATE_VARIANTS); do echo "  $$v.tex"; done
	@echo "Documented report: $(DEFAULT).tex / $(DEFAULT).pdf"
	@echo "Shared body: report-body.tex"

tables:
	$(PYTHON) results/gen_tables_from_json.py
	@if [ -f ../artifacts/_prepare_report_measured.py ]; then \
	  $(PYTHON) ../artifacts/_prepare_report_measured.py || true; \
	fi

%.pdf: %.tex report-body.tex layout-common.sty \
		results/main_results_fillin.tex results/path_suite_fillin.tex \
		results/improvement_campaign_2026-11-30.tex \
		results/multiagent_diagnosis_2026-11-30.tex \
		results/ir_vs_binding_2026-12-01.tex \
		results/bottleneck_mlp_train_val_2026-12-01.tex \
		results/m2_cvae_multisample_2026-12-02.tex \
		results/enhancement_campaign_2026-12-02.tex \
		results/phases_a_to_d_plan_2026-12-01.tex \
		results/campaign_status_diagram.tex \
		path-1.tex path-2.tex path-3.tex path-4.tex path-5.tex \
		prior-art-samples.tex
	$(MAKE) tables
	$(LATEX) $(LATEXFLAGS) $<
	$(LATEX) $(LATEXFLAGS) $<

clean:
	rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz
	# Keep PDFs unless explicitly removed:
	# rm -f $(addsuffix .pdf,$(VARIANTS))
