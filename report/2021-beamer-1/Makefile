ENGINE := pdflatex
BIB := biber

PROJECT := 2021-beamer

all:
	$(ENGINE) $(PROJECT).tex
	$(BIB)    $(PROJECT)
	$(ENGINE) $(PROJECT).tex
	$(ENGINE) $(PROJECT).tex

fast:
	$(ENGINE) $(PROJECT).tex



clean:
	rm *.bbl *.aux *.blg *.log *.gz *.thm *.dvi *.out *.toc *.snm *.nav *.bcf *xml *.vrb

