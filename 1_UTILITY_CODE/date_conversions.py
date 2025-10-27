from astropy.time import Time
from datetime import datetime

def get_utc(mjd):
    t = Time(mjd, format='mjd')
    utc_datetime = t.to_datetime()
    return utc_datetime 

def get_mjd(utc):
    dt = datetime.strptime(utc, "%d-%b-%Y %H:%M:%S")
    t = Time(dt, scale='utc')
    mjd = t.mjd

    return mjd 