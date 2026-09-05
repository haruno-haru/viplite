CC ?= cc
TARGET_MACHINE := $(shell $(CC) -dumpmachine 2>/dev/null)
UNAME_S := $(shell uname -s)
BUILD_LINUX := $(or $(if $(findstring linux,$(TARGET_MACHINE)),Linux,),$(filter Linux,$(UNAME_S)),$(if $(CROSSCOMPILE),Linux,))

PRIV_DIR := $(if $(MIX_APP_PATH),$(MIX_APP_PATH)/priv,priv)
TARGET := $(PRIV_DIR)/viplite_port
SRC := c_src/viplite_port.c

CFLAGS_COMMON := -std=c11 -O2 -Wall -Wextra -Werror=implicit-function-declaration

ifeq ($(BUILD_LINUX),Linux)
CFLAGS_COMMON += -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64
LDFLAGS_COMMON := -Wl,--as-needed -ldl
else
LDFLAGS_COMMON :=
endif

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p $(PRIV_DIR)
	$(CC) $(CFLAGS_COMMON) $(CFLAGS) -o $@ $< $(LDFLAGS_COMMON) $(LDFLAGS)

clean:
	rm -f $(TARGET) priv/viplite_port
