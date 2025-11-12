# Python script for detection of nucleation events in multimodal titration data

This program takes timetrace data for multiple detectors and detects nucleation
events in a reproducible manner.

## Usage

NOTE: The following instructions are for windows, UNIX users shall translate the
      batch commands to shell.

### 1. How to install on windows

* An Installation of python3 is needed. (This package developed on 3.13, any
  later should work.).
  The easiest way to install python3 is by following the microsoft store
  package manually.
  https://docs.python.org/3/using/windows.html#the-microsoft-store-package
  ==> It is important to install at least python3.13, NOT 3.12 <==

* Double click the link 'setup.bat' to execute the respective batch script to
  install the server and needed packages.
  A terminal should open; if asked, confirm any requests to install packages.
  It uses a virtual python environment and the pip package manager.
  The terminal should close on its own when it is done.
  If it does not close it when you can read the line "Finished, close now."

* A directory with the name 'env' should appear.

### 2. How to run on windows

* Make sure step (1) has been executed and the 'env' directory is present.

* Double click the link 'run.bat' to execute the respective batch script to
  start the application server.
  A terminal window will open that starts the panel server.
  A web browser window should open the interface.
  If not, the location can be read from the terminal output.
  Probably 'http://localhost:5060/app'
  You may be asked if python is allowed to access any public or private networks.
  This request can be denied ('Cancel') without compromising the functionality
  of the program, if all file access is local.

### 3. How to stop

* Close the browser tab opened in step (2).

* Go to the terminal window opened in (2).
  Press the [Ctrl] + [C] twice. Confirm the message.
  The terminal window should close by itself, otherwise close it by hand when
  it says "Finished, close now.".


### Problems

1. Installation seems to fail
   -> Make sure you have python installed or find out how to execute bat files.
2. Execution fails
   -> Make sure python is installed. Further make sure the python version is
      greater or equal version 3.13
3. Browser tab does not open
   -> Read the output of the terminal started by 'run.bat', lookout for a url
      (probably 'http://localhost:5060/app'), type into browser, and consider
      reporting the problem to Holger.
4. Something else seems to not work as intended
   -> Consider reporting the problem to Holger.
