#!/bin/bash
#nodata_value=-32768 # AMPL, SOSV nodata value
nodata_value=65535 # TPROD, SPROD nodata value
for file in $(ls *.tif); do
    gdal_calc.py -A $file --outfile=${file/.tif/_filled.tif} --calc="where(A==$nodata_value, 0, A)" --NoDataValue=None --overwrite
    gdal_edit.py -a_nodata $nodata_value ${file/.tif/_filled.tif}
done
