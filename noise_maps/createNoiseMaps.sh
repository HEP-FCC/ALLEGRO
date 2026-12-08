#!/usr/bin/bash

# create the noise maps of the calorimeters, in the directory where the script is run
# usage: <path to ALLEGRO>/noise_maps/createNoiseMaps.sh

xmldir=FCCee/ALLEGRO/compact/ALLEGRO_o1_v03
xmlfileFullDet=ALLEGRO_o1_v03
xmlfileECal=ECalBarrel_thetamodulemerged

# directory of the scripts (the one of this script)
scriptdir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

exec_cmd() {
    local cmd="$1"
    local log="$2"
    echo
    echo "Executing command $cmd"
    echo "Output will be recorded in file $log"
    echo
    # this will also show the output to screen
    # $cmd 2>&1 | tee $log
    # this redirects the output to file
    $cmd >  $log 2>&1
    retcode=$?
    if [ $retcode -eq 0 ]; then
        echo -e "\e[1;42mDONE\e[0m"
        echo
    else
        echo -e "\e[1;41mFAILED\e[0m"
        exit 1
    fi
}

# Create noise maps for digitisation and topoclustering
# The ecal barrel noise needs the sampling fractions: by default those of the reconstruction of the detector in
# FCC-config ($FCCCONFIG), or from a json file given with --sampling-fractions (e.g. SF.json of the sampling fractions)
#
mkdir -p log
echo "Performing a dry run of the simulation (0 events) to obtain geometry parameters for the capacitance calculation..."
exec_cmd "ddsim --numberOfEvents 0 --enableGun --compactFile $K4GEO/$xmldir/$xmlfileFullDet.xml --runType run" "log/dryRunForNoise.log"

echo "Extracting geometry and segmentation parameters for the capacitance calculation..."
exec_cmd "python -u $scriptdir/getECalBarrelNumbersForNoise.py --log log/dryRunForNoise.log --xml $K4GEO/$xmldir/$xmlfileECal.xml --output ecalBarrelNumbersForNoise.json" "log/getECalBarrelNumbersForNoise.log"

echo "Creating the ecal barrel capacitance histograms..."
exec_cmd "python -u $scriptdir/create_capacitance_file_ecalbarrel.py --geometry ecalBarrelNumbersForNoise.json" "log/createCapacitanceECalBarrel.log"

echo "Creating the ecal barrel noise histograms..."
exec_cmd "python -u $scriptdir/create_noise_file_ecalbarrel.py --geometry ecalBarrelNumbersForNoise.json" "log/createNoiseHistsECalBarrel.log"

echo "Creating the ecal endcap capacitance histograms..."
exec_cmd "python -u $scriptdir/create_capacitance_file_ecalendcap_simple.py $xmldir/$xmlfileFullDet.xml" "log/createCapacitanceECalEndcap.log"

echo "Creating the ecal endcap noise histograms..."
exec_cmd "python -u $scriptdir/create_noise_file_ecalendcap.py $xmldir/$xmlfileFullDet.xml" "log/createNoiseHistsECalEndcap.log"

echo "Creating the ecal barrel noise map..."
exec_cmd "k4run $scriptdir/noise_map.py --detector $xmldir/$xmlfileFullDet.xml --subdetectors ecalb" "log/createNoiseMapEcalBarrel.log"

echo "Creating the ecal endcap noise map..."
exec_cmd "k4run $scriptdir/noise_map.py --detector $xmldir/$xmlfileFullDet.xml --subdetectors ecale" "log/createNoiseMapEcalEndcap.log"

echo "Creating the ecal noise map..."
exec_cmd "k4run $scriptdir/noise_map.py --detector $xmldir/$xmlfileFullDet.xml --subdetectors ecalb ecale" "log/createNoiseMapEcal.log"

echo "Creating the ecal+hcal noise map..."
exec_cmd "k4run $scriptdir/noise_map.py --detector $xmldir/$xmlfileFullDet.xml --subdetectors ecalb ecale hcalb hcale" "log/createNoiseMapEcalHcal.log"

echo "Noise maps created. To compare to a previous map to check if they are identical or not, you can use utils/compareMaps.py or the compareMaps executable"
echo
echo "Files read by the reconstruction (FCC-config) and their names on the FCCSW web site"
echo "(https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/ALLEGRO/ALLEGRO_o1_v03):"
echo "  noise_capa_ecalbarrel/elecNoise_ecalbarrel.root -> elecNoise_ecalbarrel.root"
echo "  noise_capa_ecalendcap/elecNoise_ecalendcap.root -> elecNoise_ecalendcap.root"
echo "  cellNoise_map_electronicsNoiseLevel_ecalB_ECalBarrelModuleThetaMerged.root -> (same name)"
echo "  cellNoise_map_electronicsNoiseLevel_ecalE_ECalEndcapTurbine.root -> cellNoise_map_endcapTurbine_electronicsNoiseLevel.root"
echo "  cellNoise_map_electronicsNoiseLevel_ecalB_ECalBarrelModuleThetaMerged_ecalE_ECalEndcapTurbine_hcalB_HCalBarrelReadout_hcalE_HCalEndcapReadout.root -> (same name)"
