"""
Functions to convert between date formats. 
"""

##############################################################################################################

from astropy.time import Time
from datetime import datetime, timedelta

##############################################################################################################

def get_utc(mjd):
    t = Time(mjd, format='mjd')
    utc_datetime = t.to_datetime()
    return utc_datetime 


def get_utc_rounded(mjd):
    t = Time(mjd, format='mjd')
    dt = t.to_datetime()

    # Round to nearest minute:
    # If seconds ≥ 30, round up; otherwise round down.
    if dt.second >= 30:
        dt = dt + timedelta(minutes=1)

    # Return truncated to minute precision
    return dt.replace(second=0, microsecond=0)



def get_mjd(utc):
    dt = datetime.strptime(utc, "%d-%b-%Y %H:%M:%S")
    t = Time(dt, scale='utc')
    mjd = t.mjd

    return mjd 


##############################################################################################################