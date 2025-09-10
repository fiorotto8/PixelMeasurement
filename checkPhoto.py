import midas.file_reader
from datetime import datetime
import numpy as np
from matplotlib import pyplot as plt
import cygno as cy
import time
import pandas as pd

run_num = 20442

number_of_w_readed= 9
def graficiveloci(full_header,number_of_w_readed):
    if full_header[0][0]==1:
        singleplot =True
    else:
        singleplot= False
    fig, ax = plt.subplots(full_header[0][0], number_of_w_readed, figsize=(18, 3))

    for t in range(0, full_header[0][0]):
        offset = t*full_header[1][0]
        for w in range(0, number_of_w_readed):
            if singleplot:
                ax[w].plot(np.linspace(0, full_header[2][0], full_header[2][0]), w_fast[offset], label="t: {:d} w{:d}".format(t,w))
            else:
                ax[t,w].plot(np.linspace(0, full_header[2][0], full_header[2][0]), w_fast[offset], label="t: {:d} w{:d}".format(t,w))
            #ax[t,w].legend()
            offset+=1
number_of_w_readed2 = 8
def graficilentii(full_header,number_of_w_readed):
    if full_header[0][0]==1:
        singleplot =True
    else:
        singleplot= False
    fig, ax = plt.subplots(full_header[0][1], number_of_w_readed, figsize=(18, 3))

    for t in range(0, full_header[0][1]):
        offset = t*full_header[1][1]
        for w in range(0, number_of_w_readed):
            if singleplot:
                ax[w].plot(np.linspace(0, full_header[2][1], full_header[2][1]), w_slow[offset], label="t: {:d} w{:d}".format(t,w))
                #plt.ylim(0,2500)
            else:
                ax[t,w].plot(np.linspace(0, full_header[2][1], full_header[2][1]), w_slow[offset], label="t: {:d} w{:d}".format(t,w))
                 #plt.ylim(0,2500)
        #ax[t,w].legend()
            offset+=1
            
verbose = False
outplot = True
mfile = cy.open_mid(run=run_num, path='./', cloud=False, tag='', verbose=verbose)
#mfile = cy.open_mid(run=49956, path='/s3/cygno-data/', cloud=False, tag='LNGS', verbose=verbose)
odb = cy.get_bor_odb(mfile)
corrected  = odb.data['Configurations']['DRS4Correction']
channels_offsets  = odb.data['Configurations']['DigitizerOffset']
header_environment = odb.data['Equipment']['Environment']['Settings']['Names Input']
# esempio di retrive di variabili nell'odb
VREAD = odb.data['Equipment']['HV']['Variables']['Measured']
VSET = odb.data['Equipment']['HV']['Variables']['Demand']
dslow = pd.DataFrame(columns = header_environment)
print('VSET', VSET)
print('VREAD', VREAD)
##############################
for event in mfile:
    if event.header.is_midas_internal_event():
        print("Saw a special event")
        continue

    bank_names = ", ".join(b.name for b in event.banks.values())
    print("Event # %s of type ID %s contains banks %s" % (event.header.serial_number, event.header.event_id, bank_names))
    print("Received event with timestamp %s containing banks %s" % (event.header.timestamp, bank_names))
    print("%s, banks %s" % (datetime.utcfromtimestamp(event.header.timestamp).strftime('%Y-%m-%d %H:%M:%S'), bank_names))

    for bank_name, bank in event.banks.items():
            
        if ('DGH0' in bank_name): # PMTs wavform 
            full_header= cy.daq_dgz_full2header(event.banks['DGH0'], verbose=verbose)
            w_fast, w_slow = cy.daq_dgz_full2array(event.banks['DIG0'], full_header, verbose=verbose, 
                                                   corrected=corrected, ch_offset=channels_offsets)
            if outplot:
                graficiveloci(full_header,number_of_w_readed)
                plt.show()
                graficilentii(full_header,number_of_w_readed2)
                plt.show()
        if bank_name=='CAM0': # CAM image
            image, _, _ = cy.daq_cam2array(bank) # matrice delle imagine
            if outplot:
                plt.figure(figsize=(8,8))
                plt.imshow(image, vmin=99, vmax=3000)

                # Set limits for zoom (for example, zoom into the region from pixel 100 to 200 on both axes)
                plt.xlim(852, 1100)  # X-axis zoom
                plt.ylim(950, 1200)  # Y-axis zoom (Note: in imshow, the Y-axis is inverted)

                plt.show()
        if bank_name=='INPT': # SLOW channels array
            slow = cy.daq_slow2array(bank)
            dslow.loc[len(dslow)] = slow
            print(dslow)
    if event.header.serial_number == 20: 
        break