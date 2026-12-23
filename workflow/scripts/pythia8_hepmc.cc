// pythia8_hepmc.cc
// generate events with Pythia8 from a command file and write them in HepMC3 ASCII format
//
// usage: pythia8_hepmc <command file> <number of events> <seed> <output file>

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC3.h"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: " << argv[0] << " <command file> <number of events> <seed> <output file>" << std::endl;
    return 1;
  }
  const int nEvents = std::atoi(argv[2]);

  Pythia8::Pythia pythia;
  if (!pythia.readFile(argv[1]))
    return 1;
  pythia.readString("Random:setSeed = on");
  pythia.readString(std::string("Random:seed = ") + argv[3]);
  pythia.readString("Next:numberCount = 1000");
  if (!pythia.init())
    return 1;

  Pythia8::Pythia8ToHepMC toHepMC(argv[4]);
  int nWritten = 0;
  int nFailed = 0;
  while (nWritten < nEvents) {
    if (!pythia.next()) {
      // give up after too many consecutive failures
      if (++nFailed > 100)
        break;
      continue;
    }
    nFailed = 0;
    toHepMC.writeNextEvent(pythia);
    ++nWritten;
  }
  pythia.stat();
  std::cout << "Written " << nWritten << " events to " << argv[4] << std::endl;
  return nWritten == nEvents ? 0 : 1;
}
