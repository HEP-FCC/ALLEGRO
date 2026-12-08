#!/bin/bash

# set-up the Key4hep environment if not already set
if [[ -z "${KEY4HEP_STACK}" ]]; then
  source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh
else
  echo "The Key4hep stack was already loaded in this environment."
fi

if [ -z "${ALLEGRO+x}" ]; then
    ALLEGRO=../
fi


# geometry of the simulated detector, as in noise_maps/createNoiseMaps.sh (with which the reference files are made)
echo
echo "#############################"
echo "# Extracting the geometry   #"
echo "#############################"
echo
ddsim --numberOfEvents 0 --enableGun --compactFile $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml \
    --runType run > dryRunForNoise.log 2>&1 || exit 1
python $ALLEGRO/noise_maps/getECalBarrelNumbersForNoise.py --log dryRunForNoise.log \
    --xml $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ECalBarrel_thetamodulemerged.xml \
    --output ecalBarrelNumbersForNoise.json || exit 1

# test creating root file with capacitance values
echo
echo "#############################"
echo "# Creating capacitance file #"
echo "#############################"
echo
python $ALLEGRO/noise_maps/create_capacitance_file_ecalbarrel.py --geometry ecalBarrelNumbersForNoise.json || exit 1
outFile=capacitances_perSource_ecalbarrel.root
if [ ! -f $outFile ]; then
    echo "Output file missing"
    exit -1
fi

# test creating root file with noise values
echo
echo "#############################"
echo "# Creating noise histograms #"
echo "#############################"
echo
python $ALLEGRO/noise_maps/create_noise_file_ecalbarrel.py --geometry ecalBarrelNumbersForNoise.json || exit 1
outFile=noise_capa_ecalbarrel/elecNoise_ecalbarrel.root
if [ ! -f $outFile ]; then
    echo "Output file missing"
    exit -1
fi

# compare noise histograms to reference file
echo
echo "#############################"
echo "# Comparing new noise histograms to reference. If the test fails, you might need to update the reference"
echo "#############################"
echo
# reference: the file used by the reconstruction (FCC-config), on the FCCSW web site
refFile=elecNoise_ecalbarrel.root
if [ ! -f $refFile ]; then
    wget -nv https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/ALLEGRO/ALLEGRO_o1_v03/$refFile
fi
if [ ! -f $refFile ]; then
    echo "Failed to download reference file"
    exit -1
fi
python $ALLEGRO/utils/compare_ecalbarrel_noisehists.py $refFile $outFile || exit 1
rm $refFile

# test creating final noise map
echo
echo "#############################"
echo "# Creating final noise map  #"
echo "#############################"
echo
k4run $ALLEGRO/noise_maps/noise_map.py --subdetectors ecalb --detector FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml || exit 1
outFile=cellNoise_map_electronicsNoiseLevel_ecalB_ECalBarrelModuleThetaMerged.root
if [ ! -f $outFile ]; then
    echo "Output file missing"
    exit -1
fi

# compare created noise map to default one used in reconstruction
echo
echo "#############################"
echo "Comparing new map to reference one. If the test fails, you might need to update the reference"
echo "#############################"
echo
# the reference has the same name as the map made here
mkdir -p tmp
mv $outFile tmp
refFile=$outFile
outFile=tmp/$outFile
if [ ! -f $refFile ]; then
    wget -nv https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/ALLEGRO/ALLEGRO_o1_v03/$refFile
fi
if [ ! -f $refFile ]; then
    echo "Failed to download reference file"
    exit -1
fi
$ALLEGRO/install/bin/compareMaps noise $refFile $outFile --debug-events 5 -m 1 || exit 1
rm $refFile
mv $outFile .

# remove tmp if empty
if [ -z "$(find tmp -mindepth 1 -print -quit)" ]; then
    rmdir tmp
fi

echo
echo "#############################"
echo "# SUCCESS                   #"
echo "#############################"
echo
