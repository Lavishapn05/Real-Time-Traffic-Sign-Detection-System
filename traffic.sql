CREATE TABLE `user` (
    `u_id` INT(11) NOT NULL AUTO_INCREMENT,
    `uname` VARCHAR(255) NOT NULL,
    `email` VARCHAR(255) NOT NULL UNIQUE,
    `password` VARCHAR(255) NOT NULL,
    PRIMARY KEY (u_id)
)

