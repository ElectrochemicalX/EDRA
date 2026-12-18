EC-LAB SETTING FILE

Number of linked techniques : 10

EC-LAB for windows v11.61 (software)
Internet server v11.61 (firmware)
Command interpretor v11.61 (firmware)

Filename : C:\Data\Experiments\300926-B-half cell- naf 20 wb\EC\300926-B-2-Half cell- NAF 20 WB.mps

Device : SP-150e
CE vs. WE compliance from -10 V to 10 V
Electrode connection : standard
Potential control : Ewe
Ewe ctrl range : min = -10.00 V, max = 10.00 V
Safety Limits :
	Do not start on E overload
Electrode material : 
Initial state : 
Electrolyte : 
Comments : 
Current amplifier : SP-150eB-20A
Electrode surface area : 0.000 cm²
Characteristic mass : 0.001 g
Equivalent Weight : 0.000 g/eq.
Density : 0.000 g/cm3
Volume (V) : 0.001 cm³
Cycle Definition : Charge/Discharge alternance
Turn to OCV between techniques

Technique : 1
Potentio Electrochemical Impedance Spectroscopy
Mode                Single sine         
E (V)               0.0000              
vs.                 Eoc                 
tE (h:m:s)          0:00:0.0000         
record              0                   
dI                  0.000               
unit dI             mA                  
dt (s)              0.000               
fi                  100.000             
unit fi             kHz                 
ff                  0.100               
unit ff             Hz                  
Nd                  10                  
Points              per decade          
spacing             Logarithmic         
Va (mV)             10.0                
pw                  0.10                
Na                  2                   
corr                0                   
E range min (V)     -10.000             
E range max (V)     10.000              
I Range             Auto                
Bandwidth           4                   
nc cycles           0                   
goto Ns'            0                   
nr cycles           0                   
inc. cycle          0                   

Technique : 2
Cyclic Voltammetry Advanced
Ns                  0                   1                   2                   3                   4                   5                   
Ei (V)              0.000               0.000               0.000               0.000               0.000               0.000               
vs.                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 
ti (h:m:s)          0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         
dti (s)             1.0000              1.0000              1.0000              1.0000              1.0000              1.0000              
dE/dt               10.000              20.000              50.000              100.000             300.000             500.000             
dE/dt unit          mV/s                mV/s                mV/s                mV/s                mV/s                mV/s                
E1 (V)              0.100               0.100               0.100               0.100               0.100               0.100               
vs.                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 
t1 (h:m:s)          0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         
dt1 (s)             0.1000              0.1000              0.1000              0.1000              0.1000              0.1000              
Step percent        50                  50                  50                  50                  50                  50                  
N                   10                  10                  10                  10                  10                  10                  
E range min (V)     -10.000             -10.000             -10.000             -10.000             -10.000             -10.000             
E range max (V)     10.000              10.000              10.000              10.000              10.000              10.000              
I Range             Auto                Auto                Auto                Auto                Auto                Auto                
I Range min         Unset               Unset               Unset               Unset               Unset               Unset               
I Range max         Unset               Unset               Unset               Unset               Unset               Unset               
I Range init        Unset               Unset               Unset               Unset               Unset               Unset               
Bandwidth           4                   4                   4                   4                   4                   4                   
E2 (V)              -0.100              -0.100              -0.100              -0.100              -0.100              -0.100              
vs.                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 
t2 (h:m:s)          0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         
dt2 (s)             0.1000              0.1000              0.1000              0.1000              0.1000              0.1000              
nc cycles           1                   1                   1                   1                   1                   1                   
nr                  1                   1                   1                   1                   1                   1                   
Reverse Scan        0                   0                   0                   0                   0                   0                   
Ef (V)              0.000               0.000               0.000               0.000               0.000               0.000               
vs.                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 
tf (h:m:s)          0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         
dtf (s)             0.1000              0.1000              0.1000              0.1000              0.1000              0.1000              

Technique : 3
Loop
goto Ne             1                   
nt times            2                   

Technique : 4
Open Circuit Voltage
tR (h:m:s)          0:04:0.0000         
dER/dt (mV/h)       0.0                 
record              <Ewe>               
dER (mV)            0.00                
dtR (s)             2.0000              
E range min (V)     -10.000             
E range max (V)     10.000              

Technique : 5
Linear Sweep Voltammetry
tR (h:m:s)          0:00:5.0000         
dER/dt (mV/h)       0.0                 
dER (mV)            0                   
dtR (s)             1.0000              
dE/dt               50.000              
dE/dt unit          mV/s                
Ei (V)              0.000               
vs.                 Eoc                 
EL (V)              -4.000              
vs.                 Ref                 
record              <I>                 
dI                  0.000               
unit dI             µA                  
tI (s)              0.0000              
step percent        50                  
N                   10                  
E range min (V)     -10.000             
E range max (V)     10.000              
I Range             Auto                
I Range min         Unset               
I Range max         Unset               
I Range init        Unset               
Bandwidth           4                   

Technique : 6
Potentio Electrochemical Impedance Spectroscopy
Mode                Single sine         
E (V)               -1.6000             
vs.                 Ref                 
tE (h:m:s)          0:40:0.0000         
record              1                   
dI                  0.000               
unit dI             mA                  
dt (s)              1.000               
fi                  100.000             
unit fi             kHz                 
ff                  0.100               
unit ff             Hz                  
Nd                  10                  
Points              per decade          
spacing             Logarithmic         
Va (mV)             10.0                
pw                  0.10                
Na                  2                   
corr                0                   
E range min (V)     -10.000             
E range max (V)     10.000              
I Range             Auto                
Bandwidth           4                   
nc cycles           0                   
goto Ns'            0                   
nr cycles           0                   
inc. cycle          0                   

Technique : 7
Potentio Electrochemical Impedance Spectroscopy
Mode                Single sine         
E (V)               -2.0000             
vs.                 Ref                 
tE (h:m:s)          0:40:0.0000         
record              1                   
dI                  0.000               
unit dI             mA                  
dt (s)              1.000               
fi                  100.000             
unit fi             kHz                 
ff                  0.100               
unit ff             Hz                  
Nd                  10                  
Points              per decade          
spacing             Logarithmic         
Va (mV)             10.0                
pw                  0.10                
Na                  2                   
corr                0                   
E range min (V)     -10.000             
E range max (V)     10.000              
I Range             Auto                
Bandwidth           4                   
nc cycles           0                   
goto Ns'            0                   
nr cycles           0                   
inc. cycle          0                   

Technique : 8
Potentio Electrochemical Impedance Spectroscopy
Mode                Single sine         
E (V)               -2.4000             
vs.                 Ref                 
tE (h:m:s)          0:47:0.0000         
record              1                   
dI                  0.000               
unit dI             mA                  
dt (s)              1.000               
fi                  100.000             
unit fi             kHz                 
ff                  0.100               
unit ff             Hz                  
Nd                  10                  
Points              per decade          
spacing             Logarithmic         
Va (mV)             40.0                
pw                  0.10                
Na                  2                   
corr                0                   
E range min (V)     -10.000             
E range max (V)     10.000              
I Range             Auto                
Bandwidth           4                   
nc cycles           0                   
goto Ns'            0                   
nr cycles           0                   
inc. cycle          0                   

Technique : 9
Potentio Electrochemical Impedance Spectroscopy
Mode                Single sine         
E (V)               -2.8000             
vs.                 Ref                 
tE (h:m:s)          0:47:0.0000         
record              1                   
dI                  0.000               
unit dI             mA                  
dt (s)              1.000               
fi                  100.000             
unit fi             kHz                 
ff                  0.100               
unit ff             Hz                  
Nd                  10                  
Points              per decade          
spacing             Logarithmic         
Va (mV)             60.0                
pw                  0.10                
Na                  2                   
corr                0                   
E range min (V)     -10.000             
E range max (V)     10.000              
I Range             Auto                
Bandwidth           4                   
nc cycles           0                   
goto Ns'            0                   
nr cycles           0                   
inc. cycle          0                   

Technique : 10
Cyclic Voltammetry Advanced
Ns                  0                   1                   2                   3                   4                   5                   
Ei (V)              0.000               0.000               0.000               0.000               0.000               0.000               
vs.                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 
ti (h:m:s)          0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         
dti (s)             1.0000              1.0000              1.0000              1.0000              1.0000              1.0000              
dE/dt               10.000              20.000              50.000              100.000             300.000             500.000             
dE/dt unit          mV/s                mV/s                mV/s                mV/s                mV/s                mV/s                
E1 (V)              0.100               0.100               0.100               0.100               0.100               0.100               
vs.                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 
t1 (h:m:s)          0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         
dt1 (s)             0.1000              0.1000              0.1000              0.1000              0.1000              0.1000              
Step percent        50                  50                  50                  50                  50                  50                  
N                   10                  10                  10                  10                  10                  10                  
E range min (V)     -10.000             -10.000             -10.000             -10.000             -10.000             -10.000             
E range max (V)     10.000              10.000              10.000              10.000              10.000              10.000              
I Range             Auto                Auto                Auto                Auto                Auto                Auto                
I Range min         Unset               Unset               Unset               Unset               Unset               Unset               
I Range max         Unset               Unset               Unset               Unset               Unset               Unset               
I Range init        Unset               Unset               Unset               Unset               Unset               Unset               
Bandwidth           4                   4                   4                   4                   4                   4                   
E2 (V)              -0.100              -0.100              -0.100              -0.100              -0.100              -0.100              
vs.                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 
t2 (h:m:s)          0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         
dt2 (s)             0.1000              0.1000              0.1000              0.1000              0.1000              0.1000              
nc cycles           1                   1                   1                   1                   1                   1                   
nr                  1                   1                   1                   1                   1                   1                   
Reverse Scan        0                   0                   0                   0                   0                   0                   
Ef (V)              0.000               0.000               0.000               0.000               0.000               0.000               
vs.                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 Eoc                 
tf (h:m:s)          0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         0:00:0.0000         
dtf (s)             0.1000              0.1000              0.1000              0.1000              0.1000              0.1000              
