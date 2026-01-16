import os
import time
from collections import OrderedDict


class HTML:
    """This HTML class allows us to save images and write texts into a single HTML file.

     It consists of functions such as <add_header> (add a text header to the HTML file),
     <add_images> (add a row of images to the HTML file), and <save> (save the HTML to the disk).
     It is based on Python library 'dominate', a Python library for creating and manipulating HTML documents using a DOM API.
    """

    def __init__(self, web_dir, title, reflesh=0):
        """Initialize the HTML classes

        Parameters:
            web_dir (str) -- a directory that stores the webpage. HTML file will be created at <web_dir>/index.html; images will be saved at <web_dir/images/>
            title (str)   -- the webpage name
            reflesh (int) -- how often the website refresh itself; if 0; no refreshing.
        """
        self.title = title
        self.web_dir = web_dir
        self.img_dir = os.path.join(self.web_dir, 'images')
        if not os.path.exists(self.web_dir):
            os.makedirs(self.web_dir)
        if not os.path.exists(self.img_dir):
            os.makedirs(self.img_dir)

        self.doc = '<!DOCTYPE html>\n<html>\n<head>\n<meta charset="UTF-8">\n'
        self.doc += '<title>%s</title>\n' % title
        self.doc += '</head>\n<body>\n'

    def add_header(self, text):
        """Insert a header to the HTML file

        Parameters:
            text (str) -- the header text
        """
        self.doc += '<h1>%s</h1>\n' % text

    def add_images(self, ims, txts, links, width=400):
        """add images to the HTML file

        Parameters:
            ims (str list)   -- a list of image paths
            txts (str list)  -- a list of image names shown on the website
            links (str list) --  a list of hyperref links; when you click an image, it will redirect you to a new page
        """
        self.doc += '<p>\n'
        for im, txt, link in zip(ims, txts, links):
            self.doc += '<img src="%s" alt="%s" width="%d">' % (im, txt, width)
            self.doc += '<br>%s <br>\n' % txt
        self.doc += '</p>\n'

    def save(self):
        """save the current content into the HTML file"""
        self.doc += '</body>\n</html>'
        html_file = os.path.join(self.web_dir, 'index.html')
        with open(html_file, 'w') as f:
            f.write(self.doc)
        print('webpage save to: %s' % html_file)

