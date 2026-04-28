import sys
import soundfile as sf
import pyloudnorm as pyln

data, rate = sf.read(sys.argv[1])
meter = pyln.Meter(rate)
print(meter.integrated_loudness(data))