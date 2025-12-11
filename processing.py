import glob

import cv2
import numpy as np
import math
import time
from math import sqrt
from connected_components import n4algorithm, get_boxes
from PIL import Image, ImageDraw



def view_image_as_png():
    for fil in glob.glob("images/*.ppm"):
        print(fil)
        image = cv2.imread(fil)
        cv2.imwrite(f"{fil[:-4]}.png", image)


# Separate white values
def convertToLab(image):
    image_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    return image_lab

def unsharp_mask(image, filter, boost):
    filtered = apply_filter(filter, image)
    diff = image.astype(float) - filtered.astype(float)
    hc = image.astype(float) + diff*boost
    hc = np.minimum(hc, 255)
    hc = np.maximum(hc, 0)
    return hc.astype(np.uint8)

def copy_pad_image(image, pad_size):
    # pad image by copying the edges of the image
    nimage = zero_pad_image(image, pad_size)
    if len(nimage.shape)== 2:
        nimage = nimage[:, :, np.newaxis]
    nimage[0:pad_size, :, :] = np.tile(nimage[[pad_size], :, :], (pad_size, 1, 1))
    nimage[-pad_size:, :, :] = np.tile(nimage[[-pad_size-1], :, :], (pad_size, 1, 1))
    nimage[:, 0:pad_size, :] = np.tile(nimage[:, [pad_size], :], (1, pad_size, 1))
    nimage[:, -pad_size:, :] = np.tile(nimage[:, [-pad_size-1], :], (1, pad_size, 1))
    if len(image.shape) == 2:
        nimage = nimage[:, :, 0]
    return nimage


def zero_pad_image(image, pad_size):
   
    nimage = np.zeros(shape=(image.shape[0] + pad_size * 2, image.shape[1] + pad_size * 2, image.shape[2] if len(image.shape)> 2 else 1), dtype=np.uint8)
    if len(image.shape) == 2:
        nimage[pad_size:-pad_size, pad_size:-pad_size, 0] = image
    else:
        nimage[pad_size:-pad_size, pad_size:-pad_size, :] = image

    return nimage[:,:,0] if len(image.shape) == 2 else nimage


def get_mean_filter(size):
    assert size&1 # must be odd shaped
    return np.full(shape=(size, size), fill_value=1/(size * size))

def get_gaussian_filter(size, sd=1):
    # get gaussian filter with given size and sd
    assert size&1 # must be odd shaped
    dmatrix = np.zeros(shape=(size, size))
    for i in range(dmatrix.shape[0]):
        for j in range(dmatrix.shape[0]):
            dmatrix[i][j] = sqrt((i-size//2)**2 + (j-size//2)**2)
    filter = (1 / (sd * sqrt(2 * math.pi))) * np.exp(-0.5 * (dmatrix / sd)**2)
    return filter/np.sum(filter)


def apply_filter(filter, image):
    original_shape = image.shape
    if len(image.shape) == 2:
        image = image[:, :, np.newaxis]
    padded = copy_pad_image(image, (len(filter)//2))
    new_image = np.zeros(shape=image.shape)
    pad_size = filter.shape[0]//2
    for c in range(image.shape[2]):
        for i in range(pad_size, padded.shape[0]-pad_size):
            for j in range(pad_size, padded.shape[1]- pad_size):
                
                new_image[i-pad_size, j-pad_size, c] = np.round(np.sum(filter * padded[i-pad_size:i+pad_size+1, j-pad_size:j+pad_size+1, c], axis=None))
    if len(original_shape) == 2:
        new_image = new_image[:, :, 0]
    return new_image

def erosion_operator(img, kernel):
    # erode a binary image img using a kernel
    assert kernel.shape[0] == kernel.shape[1]
    assert kernel.shape[0]&1
    kernel_sum = np.sum(kernel)
    # rotate kernel
    padded_img = zero_pad_image(img, kernel.shape[0]//2)
    newimg = np.zeros(shape=img.shape, dtype=np.uint8)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            part = padded_img[i:i+kernel.shape[0], j:j+kernel.shape[1]]
            ssm = np.sum(part * kernel)
            newimg[i, j] = 1 if ssm == kernel_sum else 0
    return newimg


def dilation_operator(img, kernel):
    # dilate a binary image img using a kernel
    assert kernel.shape[0] == kernel.shape[1]
    assert kernel.shape[0]&1
    kernel = kernel[::-1, ::-1]
    padded_img = zero_pad_image(img, kernel.shape[0]//2)
    newimg = np.zeros(shape=img.shape, dtype=np.uint8)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            ssm = np.sum(padded_img[i:i+kernel.shape[0], j:j+kernel.shape[1]] * kernel)
            newimg[i, j] = 1 if ssm else 0
    return newimg

def opening_operator(img, kernel):
    eroded = erosion_operator(img, kernel)
    return dilation_operator(eroded, kernel)


            
  






def separate_white(image, l_threshold, a_b_threshold):
    # Take image in yab space and separate high L, neutrral a,b
    # values (white)
    high_l = (image[:, :, 0] >= l_threshold).astype(np.uint8)
    low_a = (np.abs(image[:,:, 1].astype(np.int16) - 128) <= a_b_threshold).astype(np.uint8)
    low_b = (np.abs(image[:,:, 2].astype(np.int16) - 128) <= a_b_threshold).astype(np.uint8)
    return high_l * low_a * low_b


def detect_edges(img, edgefile):
    # Apply Gaussian blur to reduce noise and improve edge detection
    # The kernel size (5,5) can be adjusted
    blurred_img = cv2.GaussianBlur(img, (5, 5), 0)

    # Apply Canny edge detector
    # threshold1 and threshold2 are the lower and upper thresholds for hysteresis
    edges = cv2.Canny(blurred_img, threshold1=50, threshold2=150)
    return edges

def filter_components(boxes, image_size):
    # filter components given only the analysis 
    # of bounding boxes and pixel area
    # Using star shaped erosion kernel to open it.
    min_box_area = 30 # minimum area of box
    min_area_ratio = 0.35 # minimum area of component relative to its bounding
    # boxes
    max_box_aspect_ratio = 4.5 # aspect ratio of the bounding mox must have ratio between 4
    max_area = 600                 
    positive_components = []
    for component in boxes:
        ((x1, y1, x2, y2), (ci, cj), area) = boxes[component]

        
        # cv2.imwrite(f"{fil[:extention_ind]}_component_{component}.png", img_part *255)
    # match img_part with template to decide whether it is coral or not
        # If the area of bounding_box is too small and the area of component is too small relative to
        # the bounding box ignore it
        if (x2-x1)*(y2-y1) < min_box_area:
            continue
        if area > max_area:
            continue
        if area/((x2-x1)*(y2-y1)) < min_area_ratio:
            continue
        if (x2-x1)/(y2-y1) < 1/max_box_aspect_ratio or (x2-x1)/(y2-y1) > max_box_aspect_ratio:
            continue
        # Remove big components

        
        positive_components.append(component)
    return positive_components

def show_components(components, selected):
    # Create a binary image that shows the selected components in grey
    selected = set([int(s) for s in selected])
    def vecfunction(compoent_value):
        return int(not not compoent_value) *( 100 if int(compoent_value) in selected else 255)
    vectorized = np.vectorize(vecfunction)
    
    img = vectorized(components)
    return img.astype(np.uint8)

def hu_similarity_score(bin1, bin2):
    # Ensure binary
    assert np.max(bin1) <= 1 and np.min(bin1) >= 0
    assert np.max(bin2) <= 1 and np.min(bin2) >= 0
    A = (bin1 > 0).astype(np.uint8) * 255
    B = (bin2 > 0).astype(np.uint8) * 255

    # Extract contours
    cnts1, _ = cv2.findContours(A, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts2, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not cnts1 or not cnts2:
        return np.inf

    c1 = max(cnts1, key=cv2.contourArea)
    c2 = max(cnts2, key=cv2.contourArea)

    # Hu-moment-based similarity (invariant to rotation & scale)
    score = cv2.matchShapes(c1, c2, cv2.CONTOURS_MATCH_I1, 0)
    return score

def filter_matching(image, boxes, components, templates):
    similarity_threshold = 0.8
    selected = []
    for component in components:
        matched = False
        for template in templates:
            sim = match_template(image, boxes, component, template)
            if sim < similarity_threshold:
                matched = True
                break
        if matched:
            selected.append(component)
    return selected

def compute_distance_and_angle(image_size, boxes, component):
    ((x1,y1, x2, y2), (cx, cy), area) = boxes[component]
    (ox, oy) = (image_size[0], image_size[1]//2)
    d = sqrt(int((ox - cx)**2 + (oy - cy)**2))
    angle = math.atan(float(cy - oy)/float(ox - cx))
    return d, angle





def match_template(image, boxes, component, template):
    # compute Hu's moment similarity between component of image and
    # a given template
    # get component with 5 pixel of its surrounding area as context
    ((x1,y1, x2, y2), (cx, cy), area) = boxes[component]
    image_part = image[max(0, x1-5):min(x2+5, image.shape[0]), max(0, y1-5):min(y2+5, image.shape[1])]
    return hu_similarity_score(image_part, template)

def write_image(file,image):
    # write image to file and report the time taken
    tim1 = time.time_ns()
    if image.shape == 3:
        # it is RGB image convert to BGR
        image = image[:, :, ::-1]
    cv2.imwrite(file, image)
    
    return time.time_ns() - tim1

def draw_rectangles(image, boxes, selected):
    color_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    ssimg = Image.fromarray(color_image)
    rectdraw = ImageDraw.Draw(ssimg)

# Define the rectangle coordinates (top-left and bottom-right)
# (x0, y0), (x1, y1)
    for s in selected:
        (x1, y1, x2, y2), ss, dd = boxes[s]
        rectdraw.rectangle([(y1-1,x1-1),(y2+1,x2+1)], outline = "red" ,width=1)
    return np.array(ssimg)
    




if __name__ == "__main__":


    view_image_as_png()
    image = cv2.imread("images/rose.jpg", cv2.IMREAD_COLOR_RGB)
    convertToLab(image)
    opening_kernel = np.array([[ 0, 1, 0], [0, 1, 1],  [ 0, 0, 0]])
    opening_kernel2 = np.array([[ 0, 0, 0], [1, 1, 0],  [ 0, 1, 0]])
    
    template_files = ["images/template1.png", "images/template2.png"]
    templates = [cv2.imread(template_file, cv2.IMREAD_GRAYSCALE) for template_file in template_files]
    templates = [cv2.threshold(template, 127, 1, cv2.THRESH_BINARY) for template in templates]
    templates = [t for (_, t) in templates]

    all_files = list(glob.glob("images/*.ppm")) # + list(glob.glob("images/*.jpg"))
    
    for fil in all_files:
        start_time = time.time_ns()
        total_write_time = 0
        image = cv2.imread(fil, cv2.IMREAD_COLOR_RGB)
        image_greyscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        labspace = convertToLab(image)
        extention_ind = fil.rindex(".")

        total_write_time += write_image(f"{fil[:extention_ind]}_labspace.png", labspace[:, :, 0])
        labspace[:, :, 0] = unsharp_mask(labspace[:, :, 0], get_mean_filter(7), 2.0)
        total_write_time += write_image(f"{fil[:extention_ind]}_labspace_unsharp.png", labspace[:, :, 0])
        l_threshold = 130 # experimental after trying 150, 180, 200, 220
        a_b_threshold = 15 # experiemental
        
        
                # apply unsharp mask to labspace
        
        img = separate_white(labspace, l_threshold, a_b_threshold)
        # apply unsharp mask with 7X7 mean filter on 
        image_file = f"{fil[:extention_ind]}_fore_lthres_{l_threshold}_abthres_{a_b_threshold}.png"
        
        total_write_time += write_image(image_file,img*255)
        img = opening_operator(img, opening_kernel)
        img = opening_operator(img, opening_kernel2)

        image_file = f"{fil[:extention_ind]}_fore_lthres_{l_threshold}_abthres_{a_b_threshold}_opening.png"
        total_write_time += write_image(image_file,img*255)

        # Now get connected components
        connected_components = n4algorithm(img)
        boxes = get_boxes(connected_components)

        # filter out the components that are
        # too small or thin and cover less area of their bounding
        # boxes
        selected = filter_components(boxes, img.shape)
        # show selected regions in gray
        local_ts = time.time_ns()



        
        image_file = f"{fil[:extention_ind]}_fore_lthres_{l_threshold}_abthres_{a_b_threshold}_selected.png"
        grey_image = show_components(connected_components, selected)
        total_write_time += time.time_ns() - local_ts
        total_write_time += write_image(image_file, grey_image)
        # write the image parts for visualization and template making
        # for component in selected:
        #     ((x1,y1, x2, y2), (cx, cy), area) = boxes[component]
        #     image_part = img[max(0, x1-5):min(x2+5, img.shape[0]), max(0, y1-5):min(y2+5, img.shape[1])]
        #     image_file = f"{fil[:extention_ind]}_fore_lthres_{l_threshold}_abthres_{a_b_threshold}component_{component}.png"
        #     cv2.imwrite(image_file, image_part*255)
        ss = 67
        selected = filter_matching(img, boxes, selected, templates)
        # print areas of all selected ones
        for s in selected:
            print(f"{fil} Area = {boxes[s][2]}")
            # draw rectangles around the detected pipes in original images
        local_ts = time.time_ns()
        image_file = f"{fil[:extention_ind]}_fore_lthres_{l_threshold}_abthres_{a_b_threshold}_selected_final.png"
        rect_image = draw_rectangles(image_greyscale, boxes, selected)
        total_write_time += time.time_ns() - local_ts
        image_file = f"{fil[:extention_ind]}_fore_lthres_{l_threshold}_abthres_{a_b_threshold}_rectangles.png"
        total_write_time += write_image(image_file, rect_image)

        if not len(selected):
            print(f"{fil} No corals found:")
            
        else:
            dstance_angle = [compute_distance_and_angle(img.shape, boxes, comp) for comp in selected]
            
            ind = dstance_angle.index(min(dstance_angle))
            closest, (d, angle) = selected[ind], dstance_angle[ind]
            print(f"{fil} Turn {angle*180/math.pi} degree and move {d}")
            image_file = f"{fil[:extention_ind]}_fore_lthres_{l_threshold}_abthres_{a_b_threshold}_selected_final.png"
            local_ts = time.time_ns()
            grey_image = show_components(connected_components, selected)
            total_write_time += time.time_ns() - local_ts

            total_write_time += write_image(image_file, grey_image)

        time_taken = time.time_ns() - start_time
        actuaal_processing_time = time_taken - total_write_time
        print(f"{fil} took {time_taken/1000000} ms total time to work and actual time of {actuaal_processing_time/1000000}ms for processing")
        
        

                

                




                # obtain a region slightly larger than bounding boxes
                # and make an analysis on whether there is pipe or not

                




                # get bounding box for each connected components

                
                # apply erosion operation 
        # edges = detect_edges(image)
    
   





    


    