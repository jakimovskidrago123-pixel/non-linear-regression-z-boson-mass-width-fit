# -*- coding: utf-8 -*-
"""
We are analysing The Z0 boson is an elementary particle that mediates the
weak nuclear interaction.
Our goal is to find the mass, the energy width and the life time of the 
Z0 boson.
The equation describing this is 
***
σ = [12*pi*E^(2)*Γ_ee^(2)]/[m_z^(2)*((E^(2)-m_z^(2))^(2)+m_z^(2)*Γ_z^(2))]
***
The cross-section (σ) in (GeV^(-2)) as a function of:
the the centre-of-mass energy of the colliding beam ( E ) (GeV),
partial width Γ_ee (GeV), and the two parameters we are trying to obtain
which are the mass of Z boson m_z (GeV^(2)) and width Γ_z (Gev).

We are given a data set of measurements of 2 detectors and we use
the least square-method by minmazing Chi_squared for the two parametars
the mass and the energy widht of the Z boson.

This code perfomrs this with an inbuilt function from SciPy f_min
while varying the two parametars at the same time.

It calculates the value of the mass and width that best fits the data of the 
measurements.

It also caclulates the uncertanies on these values using an inbuilt function
from Matplot library "vertecies()" that gets a set of data points that
satisy a counotour. The difference in value devided by 2 between the most
furhtest values n the mass and in width give their unceritites in the
Chi_squred_minunum + 1 counotur.

It produces a data plot with the predicted curve with data points
a 3D plot and countour plots

Last updated: 13/12/2023
@author: Drago Jakimovski UID: 11103012
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fmin

"""
here we first have the constants
PARTIAL_WIDTH it is 83.91 MeV in the equation we need it in GeV
PARTIAL_WIDTH it is 83.91 *10^(-3) GeV 
MASS_OF_Z_BOSON_STARTING = 90 GeV/c^2 - guess value for f_min
ENERGY_WIDTH_BOSON_STARING = 3 GeV - - guess value for f_min

"""
PARTIAL_WIDTH = 83.91*((10)**(-3))
MASS_OF_Z_BOSON_STARTING = 90
ENERGY_WIDTH_BOSON_STARING = 3


def read_file_filtering(file_name_for_filter):
    """
    * Reads in data from a given file and puts it into a NumPy array of
      relevant dimensions (columns and rows). In our case the first row is
      the cross-*

    1.Reads the CSV file with an inbuilt function into a NumPy array - "data_r" 

    2.Iterates through each row of the array checking for Nan or inf values 

    3.Iterates through each row of the array checking strings, for example
    comments and other errors

    4.Appends row to filtered array when all conditions are satisfied 

    Arguments:
        file_name: string

    Returns:
        filtered_data_r: NumPy array

    Raises:
        FileNotFoundError: If the file name or dictionary is incorrect
        ValueError: If the user does not input a number
        Exception: For any general error

    """
    try:

        data_r = np.genfromtxt(file_name_for_filter,
                               delimiter=',', dtype=float)

        filtered_data_r = []

        for row in data_r:

            if not np.isnan(row).any() and not np.isinf(row).any():

                if not any(isinstance(value, str) for value in row):
                    filtered_data_r.append(row)

        return np.array(filtered_data_r)

    except FileNotFoundError:
        print(f"The file '{file_name_for_filter}' was not"
              "found, try checking the file name and dictionary.")
        return None

    except ValueError as ve:
        print(f"ValueError: {ve}")
        return None

    except Exception as e:
        print(f"An error occurred: {e}")
        return None


def data_combinatioan(array_1, array_2):
    """  
    * We have data from two detectors, this function combines the data
    from the detectors into one NumPy array using "vstack."*

    1.Gets two arrays and stacks / combines them vertically in one array 

    Arguments:
        array_1: NumPy array
        array_2: NumPy array

    Returns:
        combined_data: NumPy array

    """

    combined_data = np.vstack((array_1, array_2))
    return combined_data


def remove_rows_with_zero_in_third_column(data_c):
    """"
    * Takes as an argument the vertically combined data array (two detectors).
    Because the uncertainties are in the denominator for Chi-squared function 
    it is important for them to not have a value of zero in order to avoid
    infinites and errors in the calculation. Removes/ filters each row 
    of a measurement that has an uncertainty value of zero *

    1.Find indices where the third column (uncertainties) has value of zero
    in data_c array

    2.Remove rows (measurements) where the third column has values  of zero

    Arguments:
        data_c: NumPy array

    Returns:
        final_data_c: NumPy array

    """

    zero_indices = np.where(data_c[:, 2] == 0)

    final_data_c = np.delete(data_c, zero_indices, axis=0)

    return final_data_c


def unit_conversion_cross_section(cross_section_conversion):
    """
    1.Takes the numpy array for cross_section in nanobarns (nb)
    2.Converts into natural unites GeV^(-2)
    3.Return the cross_section array in nautral units

    Arguments:
        cross_section_conversion: NumPy array

    Returns:
        cross_section_conversion_n: NumPy array
    """
    cross_section_conversion_n = cross_section_conversion*(2.5681)*(10**(-6))

    return cross_section_conversion_n


def unit_conversion_cross_section_error(cross_section_error_conversion):
    """
    1.Takes the numpy array for cross_section in nanobarns (nb)
    2.Converts into natural unites GeV^(-2)
    3.Return the cross_section array in nautral units

    Arguments:
        cross_section_error_conversion: NumPy array

    Returns:
        cross_section_error_conversion_n: NumPy array
    """
    cross_section_error_conversion_n = cross_section_error_conversion * \
        (2.5681)*(10**(-6))

    return cross_section_error_conversion_n


def function(centre_of_mass_energy, mass_z_boson, width_boson):
    """
    * 
    Returns the cross-section (σ) in (GeV^(-2)) as a function of:
    the the centre-of-mass energy of the colliding beam ( E ) (GeV),
    partial width Γ_ee (GeV), and the two parameters we are trying to obtain
    which are the mass of Z boson m_z (GeV^(2)) and width Γ_z (Gev). 
    Everything here is in natural units, where (h-bar and c) ℏ = c = 1

    *** 
    Equation: 
    σ = [12*pi*E^(2)*Γ_ee^(2)]/[m_z^(2)*((E^(2)-m_z^(2))^(2)+m_z^(2)*Γ_z^(2))]
    ***
    *

    1.Takes as arguments centre-of-mass energy of the colliding beam, mass of
    Z boson, width of Z boson (all local variables), and PARTIAL_WIDTH as 
    a global variable.

    2.Calucaltes the cross-section 

    Arguments:
        centre_of_mass_energy: NumPy array
        mass_z_boson: NumPy array
        width_boson: NumPy array

    Returns:
        cross_section: NumPy array
    """
    cross_section = (
        12 * (np.pi) * (centre_of_mass_energy**2) * (PARTIAL_WIDTH**2)
    ) / (
        (mass_z_boson**2) * (
            ((centre_of_mass_energy**2) - (mass_z_boson**2))**2 +
            (mass_z_boson * width_boson)**2
        )
    )

    return cross_section


def life_time_z_boson(width_z_boson_c):
    """
    *This function calcualtes the life the of the Z boson using this
    formula:  *** ℏ/Γ_z ***
    where ℏ is now 1.05457*10^(-24) J*s 
    and Γ_z  has units of GeV so to convert to Jouls we multiply by 
    1.602*10^(-10). The life time will be in seconds.
    Arguments:
        width_z_boson_c: float

    Returns:
        life_time_boson: float
    """
    width_z_boson_c_joules = width_z_boson_c * 1.602*10**(-10)
    return 1.05457*10 ** (-34) / width_z_boson_c_joules


def life_time_z_boson_uncertainty(uncertainty_width_z_boson_c, width_z_boson_c,
                                  life_time_z_boson_c):
    """
    *This function calcualtes uncertaintyof the life the of the Z boson
    using this formula:  *** (σ(Γ_z)/Γ_z)*𝜏 = σ(𝜏)  ***

    Arguments:
        uncertainty_width_z_boson_c: float
        width_z_boson_c: float
        life_time_z_boson_c: float


    Returns:
        life_time_boson: float
    """

    return (uncertainty_width_z_boson_c * life_time_z_boson_c) \
        / width_z_boson_c


def chi_squared(parametars_chi, centre_of_mass_energy_s, cross_section_s,
                cross_section_errors_s):
    """
    * This function calculates Chi-squared for the given data in the arguments
    of the function.
    Using the following formula:** Σ {[(y_i)-f(x_i)]/[σ_i]}^2 **
    Where y_i are the measured values for x_i and σ_i are the undercities,
    for the particular y_i and f(x_i) Is the prediction from our 
    theoretical model (equation).*

    1.Takes as an input the cross-section (y),
    the errors in the cross-section (σ), and the centre-of-mass energy
    of colliding beams (x). 

    2.Takes the parameters as tuples
    (first the mass and the second one the width), the reason for this is
    to be applicable to the minimization function f_min from SciPy.

    Arguments:
        parametars_chi: tuple (float, float)
        centre_of_mass_energy_s: NumPy array
        cross_section_s: NumPy array
        cross_section_errors_s: NumPy array


    Returns:
        chi_squared_value: float

    """
    mass_z_boson_chi_s, width_boson_chi_s = parametars_chi

    chi_squared_value = np.sum(
        (
            (cross_section_s - function(
                centre_of_mass_energy_s,
                mass_z_boson_chi_s,
                width_boson_chi_s
            )) / cross_section_errors_s
        ) ** 2
    )

    return chi_squared_value


def chi_squared_reduced(number_of_data_points, chi_squared_minumum_r):
    """
    1.This function takes as an input the measured value for the cross sedction 
    in GeV^(-2), also takes the cross section erro (GeV(-2)), the beam centre
    of mass energy, and the two parametars the mass of the boson, and the 
    energy width of the boson.
    2.It returns the value 
       Σ {[(y_i)-f(x_i)]/[σ_i]}^2

    """

    return chi_squared_minumum_r / (number_of_data_points - 2)


def chi_squared_grid(mass_z_boson_1, widht_z_boson_1, data_s):
    """
    * As the previous Chi-squared function this also calculates the value
    for chi-squared, but the inputs are different data types from the previous
    function, here the parametars are expected to be numpy arrays or
    better said 2D NumPy arrays as mesh-grids, and the
    data file is a 2D NumPy array. This 2D NumPy array has 3 columns, 
    the first column (data[:,0]) is the centre-of-mass energy,
    the second column (data[:,1]) is the cross-section and the third column
    (data[:,2]) are the errors in the cross-section. Then calculates and
    returns a meshgrid for Chi-squared*

    1. Takes as arguments the mass and widht as meshgrids
    of Z boson and the data for measurements a

    2.Iterates trough each row of the data_array, technically trough
    the values of each measurement and sums with for loop trough each
    measurement to calculate chi-squared   

    Arguments:
        mass_z_boson_1: NumPy array (2D meshgrid)
        widht_z_boson_1: NumPy array (2D meshgrid)
        data_s: NumPy array 2D

    Returns:
        chi_square: NumPy array (2D meshgrid)
    """
    chi_square = 0

    for row in data_s:
        chi_square += (((function(row[0], mass_z_boson_1, widht_z_boson_1)
                         - row[1]) / row[2])**2)

    return chi_square


def minimization(centre_of_mass_energy_m, cross_section_m,
                 cross_section_errors_m):
    """
    *Here for our minimization, we use an inbuilt function from the library
    SciPy f_min*

    1.Minimizing a function of two parameters (the mass and width), 
    but they need to be inputed in terms of on single data type, a tuple.
    That is why we constructed the first Chi-squared function that takes a 
    tuple as an argument for the parameters, as the arguments for the
    f_min function we put (entre_of_mass_energy,cross_section  and 
                           cross_section_errors) so the inbuilt function
    knows that we are minimizing the parameters.

    2.It returns values for the mass and width as a tuple 

    Arguments:
        centre_of_mass_energy_m: NumPy array
        cross_section_m: NumPy array
        cross_section_errors_m: NumPy array


    Returns:
        result[0]: tuple (float, float)

    """
    result = fmin(chi_squared, (MASS_OF_Z_BOSON_STARTING,
                                ENERGY_WIDTH_BOSON_STARING),
                  args=(centre_of_mass_energy_m,
                        cross_section_m, cross_section_errors_m),
                  full_output=True, disp=False)

    return result[0]


def outlier_detection(centre_of_mass_energy_o, cross_section_o,
                      cross_section_errors_o):
    """
    *This method is computationally expensive but it performs an outlier
    detection universally to any data sets that have very big outliers
    (like we did in our provided data) and also for not that extremely
    big outliers as well, that’s why it makes it universal and applicable. 
    The way the algorithm works is that first from the cross-section
    (which is the Y variable in our situation) it finds the
    minimum and maximum cross-section points and interprets the distance
    between them, it also finds the average error in the cross-section-error
    data. Then it calculates a number which is that distance divided
    by the average error. The reason for that is that a good assumption 
    is that the predicted curve is going to be somewhere between the minimum 
    and the maximum y points (cross-section) and that number is the maximum
    number of standard deviations a point could theoretically be away from 
    the predicted curve. Then the program iterates from N to 3 removing all 
    the points that are first N standard deviations then when it gets
    rid of N it gets rid of points N-1 standard deviations and so on until 
    we reach 3 standard deviations.*

    1.Finds the distance between max and min point in cross-section array

    2.Maximum number of standard deviations as that distance divided
    by average cross-section error

    3.Iterates trough values of N to 3 

    4.Calculates the values for the parameters ( mass and width)
    of the data set of points left at that particular iteration.

    5.Finding indexes of outliers 

    6.Only removing point form the data arrays  they are n standard deviations
    away (3 <= n < N) from the predicted curve.
    * abs [y_i – f(x_i)] > n*σ_i, for each point i *

    7.Returns filtered arrays

    Arguments:
        centre_of_mass_energy_o: NumPy array 
        cross_section_o: NumPy array 
        cross_section_errors_o: NumPy array 

    Returns:
        centre_of_mass_energy_o: NumPy array 
        cross_section_o: NumPy array 
        cross_section_errors_o: NumPy array 
    """

    first_width_in_y = np.max(cross_section_o) - np.min(cross_section_o)

    number_n = int(first_width_in_y / np.mean(cross_section_errors_o))

    for count in reversed(range(number_n + 1)):
        if count >= 3:
            mass = minimization(centre_of_mass_energy_o,
                                cross_section_o, cross_section_errors_o)[0]
            width = minimization(centre_of_mass_energy_o,
                                 cross_section_o,
                                 cross_section_errors_o)[1]
            index = np.where(np.abs(cross_section_o - function(
                centre_of_mass_energy_o, mass, width)) >
                (count * cross_section_errors_o))

            centre_of_mass_energy_o = np.delete(
                centre_of_mass_energy_o, index)

            cross_section_o = np.delete(cross_section_o, index)

            cross_section_errors_o = np.delete(
                cross_section_errors_o, index)

        else:
            break
    return centre_of_mass_energy_o, cross_section_o, cross_section_errors_o


def meshgrid_function(array_1_np, array_2_np):
    """
    *This will be usefull fo the Plots*

    1.Takes 2 1D NumPy arrays
    2.Returns 2 2D Numpy arrays (meshgrids)
    """

    return np.meshgrid(array_1_np, array_2_np)


def plot_3d_chi_squared(mass_grid_3d, width_grid_3d, chi_squred_grid_3d):
    """
    *Will be useful in order to help better the understanding the contour 
    plot of Chi-squared. A 3d paraboidal shape explain why contour plot
    has elliptical contour shapes.*

    Arguments:
        mass_grid_3d: NumPy array (2D meshgrid)
        width_grid_3d: NumPy array (2D meshgrid)
        chi_grid_3d: NumPy array 2D
    Returns:
        None

    """

    fig = plt.figure(figsize=(11, 7))

    ax_x = fig.add_subplot(111, projection='3d')

    surf = ax_x.plot_surface(mass_grid_3d, width_grid_3d, chi_squred_grid_3d,
                             cmap='magma')

    ax_x.set_xlabel('Mass of Z Boson (GeV/c^2)')
    ax_x.set_ylabel('Width of Z Boson (GeV)')
    ax_x.set_zlabel('Chi-Squared Value')
    ax_x.set_title(r'$\chi^2$ 3D Plot')

    fig.colorbar(surf, shrink=0.5, aspect=5)

    plt.show()


def plot_contour_chi_squared(mass_grid_c, width_grid_c, chi_squred_grid_c,
                             chi_squared_minumum_c,
                             mass_z_value_p, widht_z_value_p):
    """
    *This function produces a contour plot for specific levels contour lines
     Chi_squared specifically chi squared minimum +1/ +2.3 and +5.99
     this is a useful representation of how chi squared changes within this
     region of the mass and width od the z boson*

    Arguments:
        mass_grid_c: NumPy array (2D meshgrid)
        width_grid_c: NumPy array (2D meshgrid)
        chi_squred_grid_c: NumPy array 2D
        chi_squared_minumum_c: float
        mass_z_value_p: float
        widht_z_value_p: float


    Returns:
        None

    """

    plt.figure(figsize=(10, 7))

    levels = [
        chi_squared_minumum_c + 1,
        chi_squared_minumum_c + 2.3,
        chi_squared_minumum_c + 5.99
    ]

    cp = plt.contourf(mass_grid_c, width_grid_c, chi_squred_grid_c, levels=50,
                      cmap='jet')
    plt.colorbar(cp)

    contour_lines = plt.contour(
        mass_grid_c, width_grid_c, chi_squred_grid_c, levels,
        colors='black', linestyles='dotted'
    )

    level_names = {
        chi_squared_minumum_c + 1: r'$\chi^2_{\mathrm{min}} + 1$',
        chi_squared_minumum_c + 2.3: r'$\chi^2_{\mathrm{min}} + 2.3$',
        chi_squared_minumum_c + 5.99: r'$\chi^2_{\mathrm{min}} + 5.99$'
    }
    plt.clabel(contour_lines, inline=True, fontsize=14, fmt=level_names)

    plt.scatter(mass_z_value_p, widht_z_value_p,
                color='red',
                label=fr'$\chi^2_{{\mathrm{{min}}}} ='
                f'{chi_squared_minumum_c:.3f}$')

    plt.xlabel('Mass of Z Boson (GeV/c^2)')
    plt.ylabel('Width of Z Boson (GeV)')
    plt.title('Chi-Squared Contour Plot')
    plt.legend()
    plt.show()


def plot_contour_chi_squared_with_uncertainties(mass_grid_e, width_grid_e,
                                                chi_squred_grid_e,
                                                chi_squared_minumum_e):
    """
    This function finds the furthest points on the Chi-squared minimum + 1 
    contour.Specifically, it finds the furthest points to the right and left
    (corresponding to the uncertainty of the mass of the Z boson) and the 
    furthest points on the top and bottom of the contour
    (corresponding to the uncertainty of the widthof the Z boson).
    It plots these points on the contour plot.

    Arguments:
        mass_grid_e: 2D NumPy array for mass grid
        width_grid_e: 2D NumPy array for width grid
        chi_squred_grid_e: 2D NumPy array for chi-squared grid
        chi_squared_minumum_e: Minimum chi-squared value

    Returns:
        None
    """

    # Generate the contour plot
    CS = plt.contour(mass_grid_e, width_grid_e, chi_squred_grid_e,
                     levels=[chi_squared_minumum_e + 1])

    plt.contourf(mass_grid_e, width_grid_e, chi_squred_grid_e, levels=50,
                 cmap='jet')
    plt.colorbar()

    contour_path = CS.collections[0].get_paths()[0]
    vertices = contour_path.vertices

    mass_boson_coordinates = vertices[:, 0]
    width_boson_coordinates = vertices[:, 1]

    mass_min_index = np.argmin(mass_boson_coordinates)
    mass_max_index = np.argmax(mass_boson_coordinates)
    width_max_index = np.argmax(width_boson_coordinates)
    width_min_index = np.argmin(width_boson_coordinates)

    uncertainty_mass_z_boson_f = (mass_boson_coordinates[mass_max_index] -
                                  mass_boson_coordinates[mass_min_index])/2
    uncertainty_width_z_boson_f = (width_boson_coordinates[width_max_index] -
                                   width_boson_coordinates[width_min_index])/2

    plt.scatter([mass_boson_coordinates[mass_min_index],
                 mass_boson_coordinates[mass_max_index]],
                [width_boson_coordinates[mass_min_index],
                 width_boson_coordinates[mass_max_index]],
                color='black', label='Extreme mass points')

    plt.scatter([mass_boson_coordinates[width_max_index],
                 mass_boson_coordinates[width_min_index]],
                [width_boson_coordinates[width_max_index],
                 width_boson_coordinates[width_min_index]],
                color='red', label='Extreme widht points')

    plt.xlabel('Mass of Z Boson (GeV)')
    plt.ylabel('Width of Z Boson (GeV/c^2)')
    plt.title("Chi-Squared Plot Contours")
    plt.legend()
    plt.show()

    return uncertainty_mass_z_boson_f, uncertainty_width_z_boson_f


# Main code
""""
*This here is the main part of the code*

1.Asks the user if the inputed names are as he wants

2.Reads the two the data files with "read_file_filtering"

3.Combines them with "data_combinatioan"

4.Removs the rows with zero uncertainty "remove_rows_with_zero_in_third_column"

5.Splits data into 3 NumPy arrays

6.Unit conversion from nano barns to GeV

7."outlier_detection" filtering and leaving only good data

8.Using minimization function to get mass_z_boson , widht_z_boson and lifetime

9.Printing the values for mass_z_boson , widht_z_boson and lifetime and
chi_squared and chi_squared_minimum reduced.

10. Producing plots

11. Final values with uncertainties

"""
i = 1
# MAIN CODE
while (i <= 1):

    print("Hello User, The file names are : z_boson_data_1.csv and"
          " z_boson_data_2.csv, we are now going to continue")

    detector_file_1 = 'z_boson_data_1.csv'
    detector_file_2 = 'z_boson_data_2.csv'

    filtered_data_1_from_string_nan = read_file_filtering(detector_file_1)
    filtered_data_2_from_string_nan = read_file_filtering(detector_file_2)

    # here we combine the data
    filtered_data_from_string_combined = data_combinatioan(
        filtered_data_1_from_string_nan,
        filtered_data_2_from_string_nan)

    # here we remove the points with zeros in the uncertanities
    data_without_zeros = remove_rows_with_zero_in_third_column(
        filtered_data_from_string_combined)

    # Here we seperate the data given in each column
    centre_of_mass_energy_1 = data_without_zeros[:, 0]

    cross_section_1 = unit_conversion_cross_section_error(
        data_without_zeros[:, 1])

    cross_section_errors_1 = unit_conversion_cross_section(
        data_without_zeros[:, 2])

    centre_of_mass_energy_final, \
        cross_section_final, \
        cross_section_errors_final = outlier_detection(
            centre_of_mass_energy_1,
            cross_section_1,
            cross_section_errors_1
        )

    mass_z_boson_main = minimization(centre_of_mass_energy_final,
                                     cross_section_final,
                                     cross_section_errors_final)[0]

    width_z_boson_main = minimization(centre_of_mass_energy_final,
                                      cross_section_final,
                                      cross_section_errors_final)[1]

    life_time_z_boson_main = life_time_z_boson(width_z_boson_main)

    print(f"The mass value for the Z boson that we get it is:"
          f" {mass_z_boson_main:.4g} GeV/c^2.")

    print(f"The energy width value for the Z boson that we get it is:"
          f" {width_z_boson_main:.4g} GeV.")

    print(f"The life time value for the Z boson that we get it is:"
          f" {life_time_z_boson_main:.3g} s.")

    chi_suqred_min_value_1 = chi_squared([mass_z_boson_main,
                                          width_z_boson_main],
                                         centre_of_mass_energy_final,
                                         cross_section_final,
                                         cross_section_errors_final)

    print(f"The value for Chi-squared we get for those values is:"
          f" {chi_suqred_min_value_1:.3f}.")

    number_of_data_points_main = len(centre_of_mass_energy_final)

    chi_squared_reduced_min_main = chi_squared_reduced(
        number_of_data_points_main, chi_suqred_min_value_1)

    print(f"The value for Chi-squared we get for those values is:"
          f" {chi_squared_reduced_min_main:.3f}.")

    print("Here is the plot for predicted curve and data points")

    # plot the data with the predicted curve


# PLOTT
    energy_values = np.linspace(84, 96, 1000)

    cross_section_values = function(energy_values, mass_z_boson_main,
                                    width_z_boson_main)

    plt.figure(figsize=(10, 6))

    plt.plot(energy_values, cross_section_values,
             label='')

    plt.errorbar(centre_of_mass_energy_final, cross_section_final,
                 yerr=cross_section_errors_final, fmt='o', capsize=5,
                 label='Data  points with Error Bars')

    plt.xlabel('Centre-of-mass energy of the colliding beam GeV')
    plt.ylabel('Cross-section GeV')
    plt.title('Comparison of measured data and curve')
    plt.legend()
    plt.grid(True)
    plt.show()
    # PLOTTT

    print("Now the program will give first the plots and then the"
          " uncertainties")

    all_final_data = np.vstack((
        centre_of_mass_energy_final,
        cross_section_final,
        cross_section_errors_final
    )).T

    mass_boson_z_array = np.linspace(
        mass_z_boson_main - 0.04, mass_z_boson_main + 0.04, 600
    )

    width_boson_z_array = np.linspace(
        width_z_boson_main - 0.04, width_z_boson_main + 0.04, 600
    )

    mass_boson_mesh, widht_boson_mesh = meshgrid_function(
        mass_boson_z_array, width_boson_z_array
    )

    chi_for_plotting = chi_squared_grid(
        mass_boson_mesh, widht_boson_mesh, all_final_data
    )

    plot_3d_chi_squared(mass_boson_mesh, widht_boson_mesh, chi_for_plotting)

    plot_contour_chi_squared(
        mass_boson_mesh, widht_boson_mesh, chi_for_plotting,
        chi_suqred_min_value_1, mass_z_boson_main, width_z_boson_main
    )

    uncertainty_mass_z_boson, uncertainty_width_z_boson = \
        plot_contour_chi_squared_with_uncertainties(
            mass_boson_mesh, widht_boson_mesh, chi_for_plotting,
            chi_suqred_min_value_1
        )

    life_time_z_boson_uncertainty_main = life_time_z_boson_uncertainty(
        uncertainty_mass_z_boson, width_z_boson_main, life_time_z_boson_main
    )

    print(f"The uncertainty in mass for the Z boson that we get it is:"
          f" {uncertainty_mass_z_boson:.2f} GeV/c^2.")

    print(f"The uncertainty in widht for the Z boson that we get it is:"
          f" {uncertainty_width_z_boson:.3f} GeV.")

    print(f"Finally the total mass for the Z boson that we get it is: "
          f"{mass_z_boson_main:.4g} +- {uncertainty_mass_z_boson:.2f} GeV/c^2."
          )

    print(f"Finally the total width for the Z boson that we get it is: "
          f"{width_z_boson_main:.4g} +- {uncertainty_width_z_boson:.3f} GeV.")

    print(f"Finally the total life time for the Z boson that we get it is: "
          f"{life_time_z_boson_main:.3g} +-"
          f" {life_time_z_boson_uncertainty_main:.3g} s.")
    i = i+1
