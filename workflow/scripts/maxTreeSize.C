#include "TTree.h"

int maxTreeSize() {
  TTree::SetMaxTreeSize(1000000000000LL); // 1 TB
  return 0;
}

namespace {
static int i = maxTreeSize();
}
