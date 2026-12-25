# Copyright (C) 2015 Pierre de Buyl

# This file is part of vmf90

# vmf90 is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# vmf90 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with vmf90.  If not, see <http://www.gnu.org/licenses/>.

FC = gfortran
FFLAGS = -O3
PYTHON ?= python3

LIBRARY = build/libhmf.so
OBJECT_DIR = build/hmf
OBJECTS = $(addprefix $(OBJECT_DIR)/,spline_module.o Vlasov_module.o HMF_module.o hmf_api.o)

.PHONY: all hmf test clean doc
all: hmf

hmf: $(LIBRARY)

$(OBJECT_DIR):
	mkdir -p $@

$(OBJECT_DIR)/%.o: src/%.f90 Makefile | $(OBJECT_DIR)
	$(FC) $(FFLAGS) -fPIC -frecursive -J$(OBJECT_DIR) -I$(OBJECT_DIR) -c $< -o $@

$(OBJECT_DIR)/Vlasov_module.o: $(OBJECT_DIR)/spline_module.o
$(OBJECT_DIR)/HMF_module.o: $(OBJECT_DIR)/Vlasov_module.o
$(OBJECT_DIR)/hmf_api.o: $(OBJECT_DIR)/HMF_module.o

$(LIBRARY): $(OBJECTS) src/hmf.map
	$(FC) $(LDFLAGS) -shared -Wl,--version-script=src/hmf.map -o $@ $(OBJECTS)

test: hmf
	$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 or later is required")'
	$(PYTHON) -m unittest discover -s tests -v

clean:
	rm -f $(LIBRARY) $(OBJECTS) $(OBJECT_DIR)/*.mod

doc:
	cd doc && doxygen doxy_conf
